#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#include "moves.cuh"

#define CK(x) do {auto rc=(x); if(rc!=cudaSuccess){std::fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(rc)); std::exit(2);}}while(0)
using U=unsigned long long;
constexpr size_t A=257,B=513,H=13,R=7,T=3;
constexpr int sentinel=-37001;
constexpr U factor0=(1ull<<33)+117, factor1=(1ull<<32)+733;

template<typename T0> struct Vec {
    T0* dev=nullptr;
    std::vector<T0> host;
    explicit Vec(size_t size):host(size){CK(cudaMalloc(&dev,host.size()*sizeof(T0)));}
    Vec(const Vec&)=delete;
    ~Vec(){CK(cudaFree(dev));}
    void to(cudaStream_t st){CK(cudaMemcpyAsync(dev,host.data(),host.size()*sizeof(T0),cudaMemcpyHostToDevice,st));}
    void get(cudaStream_t st){CK(cudaMemcpyAsync(host.data(),dev,host.size()*sizeof(T0),cudaMemcpyDeviceToHost,st));}
};
struct Log {int index,shadow,ready,noise,x,y,halfTag,byteTag,scaleTag,err; U offN,offR;};
struct View {
    int *state;
    U *offset;
    float *level,*noise;
    float4 *srcA,*srcB,*dstA,*dstB;
    uint64_t *h,*r,*hw,*rw;
    float *scale,*sw;
    Log *trace;
};
__host__ __device__ float4 label(int at,int k,int offset){
    float tag=float(at+offset);
    return make_float4(tag,float(k),tag*1024.f+k,-tag-float(k));
}
__device__ bool same(float4 a,float4 b){
    return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w;
}
__global__ void sample(View v,int mode,bool bridge,bool omit,int stop,cudaGraphConditionalHandle cond) {
    int s=v.state[0],tid=threadIdx.x;
    __shared__ int fail;
    if(!tid)fail=0;
    __syncthreads();
    const float4 poison=make_float4(sentinel,sentinel,sentinel,sentinel);
    for(int j=tid;j<int(A);j+=blockDim.x)
        if(!same(v.dstA[j],omit?poison:label(s,j,301)))atomicOr(&fail,1);
    for(int j=tid;j<int(B);j+=blockDim.x)
        if(!same(v.dstB[j],label(s,j,701)))atomicOr(&fail,2);
    __syncthreads();
    if(tid==0){
        Log rec{};
        rec.index=s;rec.shadow=v.state[2];rec.ready=v.state[3];
        rec.noise=int(*v.noise)-1001;
        rec.x=int(v.dstA[0].x);rec.y=int(v.dstB[0].x)-701;
        rec.offN=v.offset[0];rec.offR=v.offset[1];rec.err=fail;
        if(mode==2){
            const U hn=rec.offN/factor0, rn=rec.offR/factor1;
            if(hn>=4||rn>=4||hn!=rn)rec.err|=4;
            else {
                rec.halfTag=int(v.hw[hn*H+H-1])-3001;
                rec.byteTag=int(v.rw[rn*R+R-1])-5001;
                rec.scaleTag=int(v.sw[hn*T+T-1])-7001;
            }
        }
        v.trace[s-1]=rec;
        // Single-writer stand-in for the two different end-of-step paths.
        const int next=(bridge?v.state[2]:s)+1;
        if(next!=s+1){v.trace[s-1].err|=8;cudaGraphSetConditional(cond,0);return;}
        v.state[0]=next;
        if(bridge)v.state[3]=1;
        cudaGraphSetConditional(cond,next<stop);
    }
}

static cudaGraphExec_t loop(cudaStream_t stream,View v,int stop,int width,int steps,int mode,bool bridge,bool request,int bug){
    cudaGraph_t g=nullptr;
    CK(cudaGraphCreate(&g,0));
    cudaGraphConditionalHandle handle{};
    CK(cudaGraphConditionalHandleCreate(&handle,g,1,cudaGraphCondAssignDefault));
    cudaGraphNodeParams p{};
    p.type=cudaGraphNodeTypeConditional;
    p.conditional.handle=handle;
    p.conditional.type=cudaGraphCondTypeWhile;
    p.conditional.size=1;
    cudaGraphNode_t node=nullptr;
#if CUDART_VERSION >= 13000
    CK(cudaGraphAddNode(&node,g,nullptr,nullptr,0,&p));
#else
    CK(cudaGraphAddNode(&node,g,nullptr,0,&p));
#endif
    auto body=p.conditional.phGraph_out[0];
    CK(cudaStreamBeginCaptureToGraph(stream,body,nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<width;++i){
        int slot=mode==2?i:-1;
        if(slot==0){
            preGWinCopyK<<<1,128,0,stream>>>(v.state,0,H,R,width,0,steps-1,0,8,
                    v.h,v.hw,nullptr,nullptr,v.r,v.rw,nullptr,nullptr,v.scale,v.sw,T);
        }
        const bool omit=request && mode!=0;
        // In the four-node body, s and steps+i have the same residue modulo four.
        // Fault 1 substitutes that absolute residue for the true position in this body.
        if(bug==1 && mode==2 && width==4)slot=(steps+i)%4;
        const size_t first=(omit || (bug==2 && mode==0 && request))?0:A;
        constexpr unsigned prefix=3;
        moveSlices<<<prefix+(B+255)/256,256,0,stream>>>(v.state,bridge?v.srcB:nullptr,prefix,v.noise,v.level,
             v.dstA,v.srcA,first,v.dstB,v.srcB,B,v.offset,mode?factor0:0,mode?factor1:0,slot);
        sample<<<1,128,0,stream>>>(v,mode,bridge,omit,stop,handle);
    }
    CK(cudaGetLastError());
    CK(cudaStreamEndCapture(stream,&body));
    cudaGraphExec_t out=nullptr;
    CK(cudaGraphInstantiate(&out,g,0));
    CK(cudaGraphDestroy(g));
    return out;
}

static void exercise(int steps,cudaStream_t st,int bug){
    Vec<int> idx(4); Vec<U> off(2);Vec<float> levels(steps),noise(1);
    Vec<float4> a(A*steps),b(B*steps),dstA(A),dstB(B);
    Vec<uint64_t> h(H*steps),r(R*steps),hw(4*H),rw(4*R);
    Vec<float> scale(T*steps),sw(4*T);
    Vec<Log> log(steps-1);
    View v{idx.dev,off.dev,levels.dev,noise.dev,a.dev,b.dev,dstA.dev,dstB.dev,
           h.dev,r.dev,hw.dev,rw.dev,scale.dev,sw.dev,log.dev};
    const float4 poison=make_float4(sentinel,sentinel,sentinel,sentinel);
    for(int s=0;s<steps;++s){
        levels.host[s]=float(1001+s);
        for(size_t j=0;j<A;++j)a.host[s*A+j]=label(s,int(j),301);
        for(size_t j=0;j<B;++j)b.host[s*B+j]=label(s,int(j),701);
        for(size_t j=0;j<H;++j)h.host[s*H+j]=s+3001;
        for(size_t j=0;j<R;++j)r.host[s*R+j]=s+5001;
        for(size_t j=0;j<T;++j)scale.host[s*T+j]=float(s+7001);
    }
    levels.to(st);a.to(st);b.to(st);h.to(st);r.to(st);scale.to(st);
    std::fill(dstA.host.begin(),dstA.host.end(),poison);
    std::fill(dstB.host.begin(),dstB.host.end(),poison);
    CK(cudaStreamSynchronize(st));
    auto [head,width]=plan(steps);
    for(int mode=0;mode<3;mode++)for(int bridge=0;bridge<=1;bridge++)for(int request=0;request<=1;request++){
        cudaGraphExec_t first=nullptr;
        if(head)first=loop(st,v,1+head,1,steps,mode,bridge,request,bug);
        auto rest=loop(st,v,steps,width,steps,mode,bridge,request,bug);
        for(int rep=0;rep<2;rep++){
            // Match initialization on the first run, then vary the unused shadow word.
            idx.host={1,0,rep?sentinel:0,0};idx.to(st);
            dstA.to(st);dstB.to(st);
            CK(cudaMemsetAsync(hw.dev,0,hw.host.size()*sizeof(uint64_t),st));
            CK(cudaMemsetAsync(rw.dev,0,rw.host.size()*sizeof(uint64_t),st));
            CK(cudaMemsetAsync(sw.dev,0,sw.host.size()*sizeof(float),st));
            CK(cudaMemsetAsync(log.dev,0xff,log.host.size()*sizeof(Log),st));
            if(first)CK(cudaGraphLaunch(first,st));
            CK(cudaGraphLaunch(rest,st));
            idx.get(st);log.get(st);
            CK(cudaStreamSynchronize(st));
            if(idx.host[0]!=steps)std::exit(6);
            for(auto t:log.host){
                std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%d,%d,%d,%d\n",
                    steps,head,width,mode,bridge,request,rep,t.index,t.shadow,t.ready,t.noise,t.x,t.y,t.offN,t.offR,
                    t.halfTag,t.byteTag,t.scaleTag,t.err);
            }
        }
        CK(cudaGraphExecDestroy(rest));if(first)CK(cudaGraphExecDestroy(first));
    }
}
int main(int argc,char** argv){
    if(argc>2)return 1;
    int bug=0;
    if(argc==2){
        if(!std::strcmp(argv[1],"1"))bug=1;
        else if(!std::strcmp(argv[1],"2"))bug=2;
        else if(std::strcmp(argv[1],"0"))return 1;
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    std::puts("steps,head,width,mode,bridge,request,rep,s,shadow,ready,noise,a,b,offset0,offset1,h,r,scale,error");
    for(int n:{2,3,15,16,17,18,19,20,31,32,33,199,200,201})exercise(n,st,bug);
    CK(cudaStreamDestroy(st));
    return 0;
}

/* A second implementation, using the CUDA Runtime interface and a changing device index.
   No code outside the pinned scalar and vector copy block is included. */
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "copy_kernel.cuh"
using U=unsigned long long;
#define CUDA(x) do { auto rc=(x); if (rc!=cudaSuccess) { std::fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(rc)); std::exit(2); } } while (0)

template<class T>
struct Buf {
    std::vector<T> h;
    T* p=nullptr;
    explicit Buf(size_t n):h(n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    ~Buf(){CUDA(cudaFree(p));}
    Buf(const Buf&)=delete;
    void upload(cudaStream_t st) const {
        CUDA(cudaMemcpyAsync(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice,st));
    }
    void check() const {
        std::vector<T> observed(h.size());
        CUDA(cudaMemcpy(observed.data(),p,h.size()*sizeof(T),cudaMemcpyDeviceToHost));
        if(std::memcmp(observed.data(),h.data(),h.size()*sizeof(T))) {
            std::fprintf(stderr,"Unexpected bytes in %zu elements\n",h.size());std::exit(3);
        }
    }
};

static int exercise(cudaStream_t st, size_t a, size_t b, std::mt19937& rng, bool bad) {
    const int nt=7;
    Buf<float4> src(a*nt),src2(b*nt),out(a+4),out2(b+4);
    Buf<float> levels(nt),level(3);
    Buf<U> offsets(4);
    Buf<int> step(1);
    auto value=[&](){return float(int(rng()%2000000)-1000000)/128.0f;};
    for(auto buf:{&src,&src2,&out,&out2}){
        for(auto& x:buf->h)x=make_float4(value(),value(),value(),value());
        buf->upload(st);
    }
    for(auto& x:levels.h)x=value();
    levels.upload(st);
    std::fill(level.h.begin(),level.h.end(),-99.5f);
    level.upload(st);
    std::fill(offsets.h.begin(),offsets.h.end(),0xf012abde32323232ull);
    offsets.upload(st);
    CUDA(cudaStreamSynchronize(st));
    const unsigned blocks=unsigned((std::max(a,b)+255)/256), extra=5;
    int tests=0;
    for(const int stride:{0,77}) for(const int slot:{-1,2}) for(bool omit:{false,true}){
        const U base=0x1000000b1ull, norm=8193, raw=4095;
        const size_t limit=omit?0:a;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        copyTest<<<blocks+extra,256,0,st>>>(step.p,0,extra,level.p+1,levels.p,out.p+2,src.p,limit,
              out2.p+2,src2.p,bad && omit?0:b,norm,raw,slot,base,2,stride,offsets.p+1);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamEndCapture(st,&graph));
        CUDA(cudaGraphInstantiate(&exec,graph,0));
        CUDA(cudaGraphDestroy(graph));
        // One graph, non-monotonic input. Keep exactly the previous bytes in the unused slice.
        for(int s:{3,1,0,6,2,5,4}) {
            step.h[0]=s;step.upload(st);
            CUDA(cudaGraphLaunch(exec,st));
            CUDA(cudaStreamSynchronize(st));
            const U j=stride==0?U(slot<0?s:slot):slot<0?base+U(std::max(0,s-2)*stride):U(slot*stride);
            level.h[1]=levels.h[s];
            offsets.h[1]=norm*j;offsets.h[2]=raw*j;
            if(!omit)std::memcpy(out.h.data()+2,src.h.data()+s*a,16*a);
            std::memcpy(out2.h.data()+2,src2.h.data()+s*b,16*b);
            level.check();offsets.check();out.check();out2.check();step.check();
            tests++;
        }
        CUDA(cudaGraphExecDestroy(exec));
    }
    src.check();src2.check();levels.check();
    return tests;
}
int main(int argc,char** argv){
    if(argc>2||(argc==2&&std::strcmp(argv[1],"--break-second")!=0))return 1;
    bool bad=argc==2;
    std::mt19937 rng(28175);
    cudaStream_t st;
    CUDA(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    int tests=0;
    const int pairs[][2]={{1,1},{7,16},{255,256},{256,257},{257,255},{511,513},{1025,1},{1,1025},{193*96,193*192}};
    for(const auto& shape:pairs)tests+=exercise(st,shape[0],shape[1],rng,bad);
    for(int n=200;n<=1400;n+=200)tests+=exercise(st,96*n,192*n,rng,bad);
    CUDA(cudaStreamDestroy(st));
    if(tests!=896||bad)return 4;
    std::printf("PASS %d dynamic-index graph replays\n",tests);
    return 0;
}

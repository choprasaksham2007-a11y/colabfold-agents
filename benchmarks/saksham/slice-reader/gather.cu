// Benchmark modes only. No application build, input files or persistent CUDA state.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GUARANTEE(expr) do { if(!(expr)) {fprintf(stderr,"%d: %s\n",__LINE__,#expr);exit(3);} } while(0)
#define CK(expr) do {auto r_=(expr);if(r_!=cudaSuccess){fprintf(stderr,"%d: %s: %s\n",__LINE__,#expr,cudaGetErrorString(r_));exit(2);} }while(0)

// KERNELS

constexpr int width = 768;
enum Path { COPYBUF, INDEXBUF, ADDRBUF, KEEP_COPY, STALE, MUTATED };
struct State {
    int level;
    int unused;
    int saved;
    int slot;
    unsigned long long address;
};

// A synthetic producer. In each arm it runs at least one block, sets the slot
// for the normalizer, and updates the optional snapshot only on request.
template<int mode>
__global__ void publish(State* q, const float4* preSnProjBase, float4* dstSnProj, size_t nSnProj4,
                        int bridge, int stride) {
    const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const int s=q->level;
    if (!t) {
        if (bridge) q->saved=s;
        if (mode==ADDRBUF) q->address=(unsigned long long)(preSnProjBase+size_t(s)*nSnProj4);
        LF_DT_OFF[0]=size_t(q->slot)*stride;
        LF_DT_OFF[1]=0;
    }
    if constexpr(mode==COPYBUF) {
        // COPY
    }
}

__global__ void bump(State* q, int levels) {
    if(threadIdx.x==0) {
        q->level=(q->level+37)%levels;
        q->slot=(q->slot+1)%4;
    }
}

template<typename T> struct Buffer {
    uint8_t* allocation;
    T* p;
    size_t n;
    explicit Buffer(size_t size):n(size){
        CK(cudaMalloc(&allocation,bytes()+512));
        p=reinterpret_cast<T*>(allocation+256);
        clear();
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { CK(cudaFree(allocation)); }
    size_t bytes() const { return sizeof(T)*n; }
    void clear() { CK(cudaMemset(allocation,0xa5,bytes()+512)); }
    void put(const T* src){ CK(cudaMemcpy(p,src,bytes(),cudaMemcpyHostToDevice)); }
    void guards() const {
        uint8_t data[512];
        CK(cudaMemcpy(data,allocation,256,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(data+256,allocation+256+bytes(),256,cudaMemcpyDeviceToHost));
        for(auto b:data) GUARANTEE(b==0xa5u);
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        CK(cudaMemcpy(v.data(),p,bytes(),cudaMemcpyDeviceToHost));
        guards();
        return v;
    }
    template<class F> void fill(F f) {
        std::vector<T> v(n);
        for(size_t i=0;i<n;i++)v[i]=f(i);
        put(v.data());
    }
};

static float value(int step,int t,int c) {
    return ((t*7+c*13)%31-15 + ((c&1)?-1:1)*(step+1))/256.f;
}

static float component(size_t i) {return (int((i*73+19)%63)-31)/128.f;}

struct Result {
    std::vector<float> x;
    std::vector<uint16_t> narrow;
    std::vector<uint8_t> scaled;
    bool operator==(const Result& v) const {
        return narrow==v.narrow && scaled==v.scaled && x.size()==v.x.size() &&
               memcmp(x.data(),v.x.data(),x.size()*sizeof(float))==0;
    }
};

struct Fixture {
    int n,samples,levels,dense;
    size_t entries,stride;
    Buffer<State> state{1};
    Buffer<int> idx;
    Buffer<float> mask,valid,source,staged,out;
    Buffer<half> weights,scale,shift;
    Buffer<uint16_t> out16;
    Buffer<uint8_t> norm;
    cudaStream_t stream{};
    Fixture(int n_,int samples_,int levels_,int d):
      n(n_),samples(samples_),levels(levels_),dense(d),entries(size_t(n)*d),stride(size_t(n)*width),
      idx(entries),mask(entries),valid(entries),source(stride*levels),staged(stride),out(samples*stride),
      weights(samples*entries*width),scale(stride*4),shift(stride*4),out16(samples*stride),norm(samples*stride*2){
        GUARANTEE((d==8 || d==16) && n>0 && levels>4);
        CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        source.fill([&](size_t i){return value(i/stride,(i/width)%n,i%width);});
        idx.fill([&](size_t i){return int(entries-1-i);});
        mask.fill([&](size_t i){return float((i/dense)%6!=0 && int(i%dense)<(1<<((i/dense)%4)));});
        valid.fill([](size_t i){return float(i%7!=0);});
        weights.fill([](size_t i){return __float2half_rn(component(i));});
        scale.fill([](size_t i){return __float2half_rn((int((i*7+3)%17)-8)/16.f);});
        shift.fill([](size_t i){return __float2half_rn((int((i*13+1)%29)-14)/64.f);});
        CK(cudaDeviceSynchronize());
    }
    ~Fixture(){CK(cudaStreamDestroy(stream));}
    void seed(int level,int slot,int saved=0){
        State x{level,0,saved,slot,0};
        GUARANTEE(level>=0 && level<levels && slot>=0 && slot<4);
        state.put(&x);
        CK(cudaDeviceSynchronize());
    }
    void poison(){
        CK(cudaMemset(staged.p,0xff,staged.bytes())); // NaN sentinel for an accidentally retained copy reader
        out.clear();out16.clear();norm.clear();
        CK(cudaDeviceSynchronize());
    }
    void launch(int mode,int kind,bool f16,int bridge,bool no32=false){
        const bool copy=mode==COPYBUF || mode==KEEP_COPY;
        const unsigned blocks=copy ? unsigned((stride/4+255)/256):1u;
        auto producer=copy? publish<COPYBUF> : mode==ADDRBUF? publish<ADDRBUF> : publish<INDEXBUF>;
        producer<<<blocks,256,0,stream>>>(state.p,reinterpret_cast<const float4*>(source.p),
               reinterpret_cast<float4*>(staged.p),stride/4,bridge,int(stride));
        CK(cudaPeekAtLastError());
        const dim3 grid(n,samples);
        const float* buf=(mode==COPYBUF || mode==STALE) ? staged.p : source.p;
        const int* index=(mode==MUTATED) ? &state.p->saved : &state.p->level;
        auto dest=reinterpret_cast<__nv_bfloat16*>(out16.p);
        float* wide=no32?nullptr:out.p;
        GUARANTEE(kind || wide!=nullptr);
#define COMMON weights.p,idx.p,valid.p,mask.p,wide,n,dense,width,entries,buf,dest
#define NORMAL COMMON,scale.p,shift.p,width,norm.p,1.f
#define RUN(K,A,...) do {if(mode==COPYBUF || mode==STALE) {copybuf::K A<<<grid,96,0,stream>>>(__VA_ARGS__);} \
    else if(mode==ADDRBUF){addrbuf::K A<<<grid,96,0,stream>>>(__VA_ARGS__,&state.p->address);} \
    else {indexbuf::K A<<<grid,96,0,stream>>>(__VA_ARGS__,index);} }while(0)
#define COMMA ,
        if (kind==0) {
            if(f16)RUN(aggregateGatherHK8,<true>,COMMON);
            else RUN(aggregateGatherHK8,<false>,COMMON);
        }else if(kind==1){
            if(f16)RUN(aggregateGatherLnHK8,<false COMMA true>,NORMAL);
            else RUN(aggregateGatherLnHK8,<false COMMA false>,NORMAL);
        }else{
            if(f16)RUN(aggregateGatherLnHK8,<true COMMA true>,NORMAL);
            else RUN(aggregateGatherLnHK8,<true COMMA false>,NORMAL);
        }
#undef COMMON
#undef NORMAL
#undef RUN
#undef COMMA
        CK(cudaPeekAtLastError());
        bump<<<1,1,0,stream>>>(state.p,levels);
        CK(cudaPeekAtLastError());
    }
    Result get() const {
        CK(cudaStreamSynchronize(stream));
        staged.guards();state.guards();
        return {out.get(),out16.get(),norm.get()};
    }
    void verify(const Result& r,int level,int kind,bool f16,bool no32)const{
        for(int t=0;t<n;t++) for(int k=0;k<samples;k++)for(int c=0;c<width;c++){
            int count=t%6?1<<(t%4):0;
            float sum=0;
            for(int j=0;j<count;j++){
                size_t i=t*dense+j;
                if(i%7!=0)sum+=std::max(0.f,component((entries*(k+1)-i-1)*width+c));
            }
            const float ref=(count ? sum/count:0.f)+value(level,t,c);
            const size_t i=size_t(k)*stride+t*width+c;
            if(!no32) GUARANTEE(r.x[i]==ref);
            const auto expected=f16?__half_as_ushort(__float2half_rn(ref/64)):
                    __bfloat16_as_ushort(__float2bfloat16_rn(ref));
            GUARANTEE(r.narrow[i]==expected);
        }
        if(no32)for(float x:r.x){unsigned bits;memcpy(&bits,&x,4);GUARANTEE(bits==0xa5a5a5a5u);}
        const size_t live=kind==0?0:samples*stride*(kind==1?2:1);
        for(size_t i=live;i<r.scaled.size();i++)GUARANTEE(r.scaled[i]==0xa5u);
    }
};

struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exe{};
    cudaStream_t s;
    Graph(Fixture& f,int arm,int kind,bool f16,int bridge,bool no32,int steps=1):s(f.stream){
        CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<steps;i++)f.launch(arm,kind,f16,bridge,no32);
        CK(cudaStreamEndCapture(s,&g));
        size_t n=0;
        CK(cudaGraphGetNodes(g,nullptr,&n));
        GUARANTEE(n==size_t(steps*3));
        CK(cudaGraphInstantiate(&exe,g,0));
    }
    Graph(const Graph&)=delete;
    ~Graph(){CK(cudaGraphExecDestroy(exe));CK(cudaGraphDestroy(g));}
    void run(){CK(cudaGraphLaunch(exe,s));}
};

static uint64_t digest(const Result& row){
    uint64_t x=14695981039346656037ull;
    auto hash=[&](const auto &a){
        auto p=reinterpret_cast<const uint8_t*>(a.data());
        for(size_t i=0;i<sizeof(a[0])*a.size();i++) x=(x^p[i])*1099511628211ull;
    };
    hash(row.x);hash(row.narrow);hash(row.scaled);return x;
}

static void validate(Fixture& f,int kind,bool f16,int bridge,bool no32){
    Graph a(f,COPYBUF,kind,f16,bridge,no32);
    Graph b(f,INDEXBUF,kind,f16,bridge,no32);
    Graph c(f,ADDRBUF,kind,f16,bridge,no32);
    Graph retained(f,KEEP_COPY,kind,f16,bridge,no32);
    Graph wrong(f,MUTATED,kind,f16,bridge,no32);
    Graph old(f,STALE,kind,f16,bridge,no32);
    for(int level : {0,1,4,9,16,92,95,159,160,199,200}){
        int slot=((level+2)/3)%4; // deliberately independent of the absolute index
        f.seed(level,slot); f.poison(); a.run(); Result ref=f.get();
        f.verify(ref,level,kind,f16,no32);
        auto trial=[&](Graph& graph){
            f.seed(level,slot); f.poison(); graph.run();
            auto r=f.get();
            auto q=f.state.get().front();
            GUARANTEE(q.level==(level+37)%f.levels && q.slot==(slot+1)%4);
            GUARANTEE(q.saved==(bridge?level:0));
            return r;
        };
        GUARANTEE(trial(b)==ref); GUARANTEE(trial(c)==ref);
        GUARANTEE(trial(retained)==ref);
        bool snapshotWrong=!(trial(wrong)==ref);
        bool staleWrong=!(trial(old)==ref);
        GUARANTEE(snapshotWrong==(!bridge && level!=0));
        GUARANTEE(staleWrong);
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%016llx\n",
               f.n,f.samples,f.dense,kind,int(f16),bridge,int(no32),level,slot,
               int(snapshotWrong),int(staleWrong),(unsigned long long)digest(ref));
    }
}

static void checkAll(){
    puts("rows,batch,dense,kind,fp16,bridge,skip32,level,slot,missing_snapshot,old_reader,digest");
    for(int n:{1,9,33,65}){
        Fixture f(n,n==1||n==33?1:5,201,n<32?8:16);
        for(int kind=0;kind<3;kind++)for(bool f16:{false,true})for(int bridge:{0,1})
            for(int no32=0;no32<=(kind!=0);no32++)
                validate(f,kind,f16,bridge,no32);
        fflush(stdout);
    }
}

static void bench(int n,int kind,int cycle){
    constexpr int steps=16;
    Fixture f(n,5,200,8);
    bool halfOut=(kind==1);
    Graph a(f,COPYBUF,kind,halfOut,0,kind!=0,steps);
    Graph b(f,INDEXBUF,kind,halfOut,0,kind!=0,steps);
    Graph c(f,ADDRBUF,kind,halfOut,0,kind!=0,steps);
    Graph retained(f,KEEP_COPY,kind,halfOut,0,kind!=0,steps);
    Graph* arms[]={&a,&b,&c,&retained};
    cudaEvent_t start,end;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
    auto time=[&](int arm,int level){
        f.seed(level,level%4);
        CK(cudaEventRecord(start,f.stream));arms[arm]->run();
        CK(cudaEventRecord(end,f.stream));CK(cudaEventSynchronize(end));
        float ms;
        CK(cudaEventElapsedTime(&ms,start,end));
        GUARANTEE(ms>0);
        return ms*1000.0/steps;
    };
    auto compare=[&](int level){
        f.poison(); time(0,level);auto v=f.get();
        f.verify(v,(level+37*(steps-1))%f.levels,kind,halfOut,kind!=0);
        for(int i:{1,2,3}){
            f.poison();time(i,level);
            GUARANTEE(f.get()==v);
        }
    };
    compare(11);
    for(int i=0;i<3;i++)for(int arm=0;arm<4;arm++)time(arm,i+1);
    puts("rows,kind,cycle,block,slot,mode,level,us_per_step");
    for(int block=0;block<12;block++){
        const int level=(12+29*block+17*cycle)%f.levels;
        constexpr int sequence[8]={0,1,3,2,2,3,1,0};
        for(int pos=0;pos<8;pos++){
            int arm=(sequence[pos]+block+cycle)%4;
            double us=time(arm,level);
            printf("%d,%d,%d,%d,%d,%d,%d,%.6f\n",n,kind,cycle,block,pos,arm,level,us);
        }
    }
    compare(197);
    CK(cudaEventDestroy(start)); CK(cudaEventDestroy(end));
}

int main(int argc,char**argv){
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};CK(cudaGetDeviceProperties(&prop,0));
    GUARANTEE(prop.major==8 && prop.minor==6);
    if(argc==1){checkAll();return 0;}
    GUARANTEE(argc==4);
    int n=atoi(argv[1]),kind=atoi(argv[2]),cycle=atoi(argv[3]);
    GUARANTEE((n==200 || n==400) && kind>=0 && kind<=2 && (cycle==0 || cycle==1));
    bench(n,kind,cycle);
    return 0;
}

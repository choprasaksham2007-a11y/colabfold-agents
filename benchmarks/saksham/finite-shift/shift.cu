#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CK(x) do{auto rc=(x); if(rc!=cudaSuccess){std::fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(rc));std::exit(2);}}while(0)

// HELPERS
constexpr int tiles=16, n=tiles*64;
struct Case {int pos,low,mask,threshold;};
struct Out {unsigned mask,bad,live;};

__device__ bool valid(const Case &c,int t,int k){
    switch(c.mask){
        case 0: return true;
        case 1: return t!=c.pos;
        case 2: return t==c.pos;
        case 3: return false;
        case 4: return k%2==0;
        case 5: return k==0;
        case 6: return k==63;
        case 7: return t%2==0;
        default: return (t+k)%4!=1;
    }
}

// Every row has identical logits. Every dot product is zero. One warp handles a case.
// Score and key membership are exact inputs to the isolated reduction fragments.
__global__ void original(const Case *inputs,Out *results){
    const int lane=threadIdx.x;
    const auto c=inputs[blockIdx.x];
    __shared__ uint32_t sBad;
    __shared__ float sL[2][tiles],sW[1][1][32];
    if(!lane)sBad=0;
    __syncwarp();
    // WARP
    for(int j=lane/4;j<tiles;j+=8){
        constexpr int t0=0;
        constexpr bool liveR=true;
        constexpr float qkScale=1;
        const float score=float(c.low+(j==c.pos?4:0));
        for(int r=0;r<2;r++){
            float lg[16],mx=-1e30f;
            bool bad=false;
            for(int x=0;x<8;x++){
                const int kk=8*x+(lane%4)*2;
                const int k=j*64+kk;
                const auto v=__float2half2_rn(0.f);
                const auto b=__floats2half2_rn(valid(c,j,kk)?score:-INFINITY,valid(c,j,kk+1)?score:-INFINITY);
                // ORIG_LSE
        }
    }
    __syncwarp();
    constexpr int qt=0,hf=0;
    // ORIG_WEIGHT
    __syncwarp();
    constexpr uint32_t fullM=0xffffu;
    const int minKeep=3,rStep=c.threshold;
    const float massTarget=0.7f;
    const bool forceDense=(sBad!=0u);
    // ORIG_MASK
    const unsigned result=pickMask(sW[0][0][lane],0u,false);
    const unsigned live=__ballot_sync(~0u,lane<tiles && sL[0][lane]>-1e20f);
    if(!lane)results[blockIdx.x]={result,sBad,live};
}

template<bool fix>
__global__ void fused(const Case *inputs,Out *results){
    const auto c=inputs[blockIdx.x];
    const int lane=threadIdx.x,tid4=lane%4;
    constexpr int m0=0,m1=8,wg=0,rowsQ=2*tiles;
    __shared__ uint32_t sBad;
    __shared__ float sLse[1][9][tiles];
    __shared__ struct Buffers {float sW[1][1][32];} su;
    uint32_t badBits=0;
    if(!lane)sBad=0;
    __syncwarp();
    for(int kt=lane/4;kt<tiles;kt+=8){
        uint32_t d[16],mInf=0;
        const float score=float(c.low+(kt==c.pos?4:0));
        // Simulate the accumulator immediately after a zero dot product.
        for(int i=0;i<16;i++){
            const int k=(i/2)*8+2*tid4;
            const bool a=valid(c,kt,k),b=valid(c,kt,k+1);
            const uint32_t lo=__half_as_ushort(__float2half_rn(a?score:0.f));
            const uint32_t hi=__half_as_ushort(__float2half_rn(b?score:0.f));
            d[i]=lo|(hi<<16);
            mInf|=(uint32_t(!a)<<(2*i))|(uint32_t(!b)<<(2*i+1));
        }
        // RESTORE
        // NEW_LSE
        if(!tid4) {
            if(sLse[0][0][kt]!=sLse[0][8][kt])badBits|=2;
            sLse[0][1][kt]=sLse[0][8][kt];
        }
    }
    if(badBits)atomicOr(&sBad,badBits);
    __syncwarp();
    constexpr int qt=0,hf=0;
    // NEW_WEIGHT
    __syncwarp();
    constexpr uint32_t fullM=0xffffu;
    const int minKeep=3,thrPct=c.threshold;
    constexpr float massFloor=0.7f;
    // NEW_MASK
    const unsigned result=pickMask(su.sW[0][0][lane],0u,false);
    const unsigned live=__ballot_sync(~0u,lane<tiles && sLse[0][0][lane]>-1e20f);
    if(!lane)results[blockIdx.x]={result,sBad,live};
}

int main(){
    std::vector<Case> cases;
    for(int low:{0,-4,-4992,-4996,-5000,-5004,-6144,-8192})
        for(int pos=0;pos<16;pos++)for(int mask=0;mask<9;mask++)
            for(int threshold:{40,50})cases.push_back({pos,low,mask,threshold});
    Case* in=nullptr;
    Out* out=nullptr;
    int count=int(cases.size());
    std::vector<Out> host(count*3);
    CK(cudaMalloc(&in,cases.size()*sizeof(Case)));
    CK(cudaMalloc(&out,host.size()*sizeof(Out)));
    CK(cudaMemcpy(in,cases.data(),cases.size()*sizeof(Case),cudaMemcpyHostToDevice));
    CK(cudaMemset(out,0xab,host.size()*sizeof(Out)));
    original<<<count,32>>>(in,out);
    CK(cudaGetLastError());
    fused<false><<<count,32>>>(in,out+count);
    CK(cudaGetLastError());
    fused<true><<<count,32>>>(in,out+2*count);
    CK(cudaGetLastError());
    CK(cudaMemcpy(host.data(),out,host.size()*sizeof(Out),cudaMemcpyDeviceToHost));
    CK(cudaFree(out));CK(cudaFree(in));
    std::puts("lower,strong,layout,threshold,stock,bad0,live0,fused,bad1,live1,control,bad2,live2");
    for(int i=0;i<count;i++){
        auto x=cases[i];
        std::printf("%d,%d,%d,%d",x.low,x.pos,x.mask,x.threshold);
        for(int j=0;j<3;j++){
            auto r=host[i+count*j];
            std::printf(",%u,%u,%u",r.mask,r.bad,r.live);
        }
        std::puts("");
    }
}

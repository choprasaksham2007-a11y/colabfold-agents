#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" cudaError_t launch_left(int*);
extern "C" cudaError_t launch_right(int*);
static void check(cudaError_t e) {
    if(e!=cudaSuccess){
        std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
        std::exit(2);
    }
}
int main(){
    int h[2]={-1,-1},*d=nullptr;
    check(cudaMalloc(&d,sizeof(h)));
    check(cudaMemset(d,0xff,sizeof(h)));
    check(launch_left(d));
    check(launch_right(d+1));
    check(cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    std::printf("%d %d\n",h[0],h[1]);
}

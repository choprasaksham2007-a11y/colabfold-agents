#include <cuda_runtime.h>
#ifndef SIDE
#error "SIDE must be 0 or 1"
#endif
#ifndef VALUE
#error "VALUE is the constant initializer"
#endif
#if SIDE
#define WORD value_right
#define OP read_right
#define START launch_right
#else
#define WORD value_left
#define OP read_left
#define START launch_left
#endif

__constant__ int WORD = VALUE;
extern "C" __global__ void OP(int *p) { *p = WORD; }
extern "C" cudaError_t START(int *p) {
    OP<<<1,1>>>(p);
    return cudaGetLastError();
}

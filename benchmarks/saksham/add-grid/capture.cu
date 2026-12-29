// Capture actual host launchers without executing the oversized logical arrays.
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

inline cudaStream_t STREAM = cudaStreamPerThread;
#include "isolated.cuh"

static void require(cudaError_t error, int line) {
    if (error != cudaSuccess) {
        fprintf(stderr, "Line %d: %s\n", line, cudaGetErrorString(error));
        exit(2);
    }
}
#define OK(expr) require((expr), __LINE__)
template <typename T> T arg(void *src) {
    T value;
    memcpy(&value, src, sizeof(T));
    return value;
}

static void inspect(size_t rows, int C, bool bias, float *y, float *x, bool aligned) {
    const size_t n = rows * C;
    OK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    if (bias) launchAddBiasK(y, x, rows, C);
    else launchAddK(y, x, n);
    OK(cudaGetLastError());
    cudaGraph_t g;
    OK(cudaStreamEndCapture(STREAM, &g));
    size_t count = 0;
    OK(cudaGraphGetNodes(g, nullptr, &count));
    assert(count == 1);
    cudaGraphNode_t node;
    OK(cudaGraphGetNodes(g, &node, &count));
    cudaKernelNodeParams p{};
    OK(cudaGraphKernelNodeGetParams(node, &p));
    const bool vec = aligned && (bias ? size_t(C) : n) % 4 == 0;
    size_t perBlock = vec ? 1024u : 256u;
    assert(p.gridDim.x == (n - 1) / perBlock + 1);
    assert(p.blockDim.x == 256 && p.sharedMemBytes == 0);
    assert(p.blockDim.y == 1 && p.blockDim.z == 1 && p.gridDim.y == 1 && p.gridDim.z == 1);
    assert(p.kernelParams && arg<float *>(p.kernelParams[0]) == y);
    assert(arg<const float *>(p.kernelParams[1]) == x);
    assert(arg<size_t>(p.kernelParams[2]) == (bias ? rows : n));
    if (bias) assert(arg<int>(p.kernelParams[3]) == C);
    OK(cudaGraphDestroy(g));
}

int main() {
    OK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking));
    float *y, *x;
    OK(cudaMalloc(&x, 16)); OK(cudaMalloc(&y, 16));
    unsigned count = 0;
    using Shape = std::pair<size_t, int>;
    for (auto shape : {Shape{1, 1}, Shape{1, 256}, Shape{1, 257}, Shape{1, 1023},
            Shape{1, 1024}, Shape{1, 1028}, Shape{4, 257}, Shape{65, 68}, Shape{4096, 64},
            Shape{40000, 64}, Shape{160000, 64}, Shape{160000, 128}, Shape{262144, 128},
            Shape{67108863, 64}, Shape{67108864, 64}, Shape{67108865, 64},
            Shape{4294967297ULL, 3}, Shape{4294967297ULL, 68}}) {
        for (bool bias : {false, true})
            for (int oy = 0; oy < 4; ++oy)
                for (int ox = 0; ox < 4; ++ox) {
                    inspect(shape.first, shape.second, bias, y + oy, x + ox, !oy && !ox);
                    ++count;
                }
    }
    OK(cudaFree(x)); OK(cudaFree(y));
    OK(cudaStreamDestroy(STREAM));
    printf("PASS %u CUDA graph captures, including logical sizes above 2^32\n", count);
}

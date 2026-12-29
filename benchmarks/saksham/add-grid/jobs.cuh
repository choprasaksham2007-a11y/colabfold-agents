#pragma once
// Isolated numerical checks and paired event timings on generated fp32 arrays.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdint.h>
#include <utility>
#include <vector>

inline cudaStream_t STREAM = cudaStreamPerThread;
#include "isolated.cuh"

static void check(cudaError_t e, int line) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA at line %d: %s\n", line, cudaGetErrorString(e));
        exit(2);
    }
}
#define CHECK(expr) check((expr), __LINE__)

struct Device {
    float *p;
    explicit Device(size_t count) { CHECK(cudaMalloc(&p, count * sizeof(float))); }
    ~Device() { CHECK(cudaFree(p)); }
    Device(const Device &) = delete;
    void upload(const std::vector<float>& host) {
        CHECK(cudaMemcpyAsync(p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        CHECK(cudaStreamSynchronize(STREAM));
    }
    void compare(const std::vector<float>& ref, const char *label) {
        std::vector<float> got(ref.size());
        CHECK(cudaMemcpyAsync(got.data(), p, got.size() * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
        CHECK(cudaStreamSynchronize(STREAM));
        if (memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0) return;
        for (size_t j = 0; j < got.size(); ++j) {
            if (memcmp(&ref[j], &got[j], sizeof(float))) {
                fprintf(stderr, "%s mismatch at %zu: %a != %a\n", label, j, got[j], ref[j]);
                exit(3);
            }
        }
    }
};

struct Job {
    bool bias;
    size_t rows;
    int C;
    float *y;
    const float *x;
    void run(bool reduced) const {
        if (bias) {
            if (reduced) launchAddBiasK(y, x, rows, C);
            else addBiasK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, rows, C);
        } else {
            if (reduced) launchAddK(y, x, rows * C);
            else addK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, rows * C);
        }
    }
};

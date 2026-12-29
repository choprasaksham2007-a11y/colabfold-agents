// Isolate the treatment of a single half. No model data or model execution.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#define CK(x) do { const auto e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e)); return 2; } } while (0)

// PREDICATE

// Pattern runs fastest, then the selected half, the mask variant and the tail.
__global__ void classify(unsigned char *out) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t word = id & 65535u;
    const unsigned pos = (id >> 16) % 32u;
    const unsigned kind = (id >> 21) % 4u;
    const unsigned tail = id >> 23;
    const int m0 = 0, m1 = 8;
    const int rowsQ = tail == 0 ? 0 : tail == 1 ? 1 : tail == 2 ? 8 : tail == 3 ? 9 : 16;
    const uint32_t bit = 1u << pos;
    const uint32_t mInf = kind == 0 ? 0u : kind == 1 ? bit : kind == 2 ? (1u << (pos ^ 1u)) : ~bit;
    uint32_t d[16] = {};
    d[pos / 2] = word << (16 * (pos % 2));
    uint32_t badBits = 0;
// FRAGMENT
    out[id] = static_cast<unsigned char>(badBits);
}

int main() {
    constexpr unsigned count = 5u * 4u * 32u * 65536u;
    std::vector<unsigned char> host(count);
    unsigned char *device = nullptr;
    CK(cudaMalloc(&device, count));
    CK(cudaMemset(device, 0xa5, count));
    classify<<<count / 256, 256>>>(device);
    CK(cudaGetLastError());
    CK(cudaMemcpy(host.data(), device, count, cudaMemcpyDeviceToHost));
    CK(cudaFree(device));
    std::puts("rows,mask,slot,checked,flagged");
    unsigned i = 0;
    for (const int rows : {0, 1, 8, 9, 16}) {
        for (unsigned variant = 0; variant < 4; ++variant) {
            for (unsigned slot = 0; slot < 32; ++slot) {
                const bool live = rows > ((slot % 4 < 2) ? 0 : 8);
                unsigned flagged = 0;
                for (unsigned bits = 0; bits < 65536; ++bits) {
                    const bool finite = bits % 32768 < 31744;
                    const bool masked_neg_inf = (bits == 64512 && variant == 1);
                    const unsigned want = live && !finite && !masked_neg_inf;
                    const unsigned got = host[i++];
                    if (got != want) {
                        std::fprintf(stderr, "rows=%d variant=%u slot=%u bits=%04x expected=%u observed=%u\n",
                                     rows, variant, slot, bits, want, got);
                        return 1;
                    }
                    flagged += got;
                }
                std::printf("%d,%u,%u,65536,%u\n", rows, variant, slot, flagged);
            }
        }
    }
    return i == count ? 0 : 3;
}

"""Compare original and proposed shared addresses against a separate CPU oracle."""
from argparse import ArgumentParser
from pathlib import Path
from build_check import REVISIONS, sources
from itertools import product
import subprocess
import tempfile

def snippet(src):
    start = src.index(" streamRows8_4x4K(const __grid_constant__ Params p)")
    end = src.index("  const uint32_t q0Addr =", start)
    part = src[src.index("  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;", start):end]
    assert part.count("  const uint32_t smBase = su(smem);") == 1
    assert "extern __shared__ __align__(1024) uint8_t smem[];" in src[start:end]
    return part.replace("  const uint32_t smBase = su(smem);", "")


def inputs(args):
    old, new, _ = sources(args)
    return snippet(old), snippet(new)


HEADER = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#define CHECK(call) do { const auto rc=(call); if(rc!=cudaSuccess) { fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc)); exit(2); } } while(false)
#else
#define HD inline
#endif
struct Four { uint32_t a[4]; };
template <bool BT, int LAST, int EXPF, bool AF3_FL8_BIAS_XOR>
HD Four original(int warp, int lane, uint32_t smBase) {
@@OLD@@
    return {{bBase0, bBase1, bBase2, bBase3}};
}
template <bool BT, int LAST, int EXPF, bool AF3_FL8_BIAS_XOR>
HD Four changed(int warp, int lane, uint32_t smBase) {
@@NEW@@
    return {{bBase0, bBase1, bBase2, bBase3}};
}

struct Pair { Four base, candidate; };
template <bool BT, int LAST, int EXPF, bool Enabled>
HD Pair addresses(int tid, unsigned start) {
    int warp = tid / 32, lane = tid % 32;
    return {original<BT,LAST,EXPF,Enabled>(warp, lane, start),
            changed<BT,LAST,EXPF,Enabled>(warp, lane, start)};
}

#ifdef __CUDACC__
template <bool BT, int LAST, int EXPF, bool Enabled>
__global__ void record(Pair *out) {
    out[blockIdx.x * 128 + threadIdx.x] =
        addresses<BT,LAST,EXPF,Enabled>(threadIdx.x, blockIdx.x * 128u);
}
#endif

constexpr unsigned blocks = 228 * 1024 / 128, n = blocks * 128;
static unsigned long long checked = 0;

template <bool BT, int LAST, int EXPF, bool Enabled>
void test(Pair *host, Pair *device) {
#ifdef __CUDACC__
    record<BT,LAST,EXPF,Enabled><<<blocks,128>>>(device);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host, device, n * sizeof(Pair), cudaMemcpyDeviceToHost));
#else
    (void)device;
    for (unsigned i=0; i<n; ++i) host[i] = addresses<BT,LAST,EXPF,Enabled>(i%128, i/128*128u);
#endif
    for (unsigned i=0; i<n; ++i) {
        unsigned w = (i/32)%4, lane = i%32;
        for (unsigned group=0; group<4; ++group) {
            // Compute row and column independently before applying the row swizzle.
            unsigned r = BT ? group*16 + (lane/16)*8 + lane%8 : w*16 + lane%16;
            unsigned c = BT ? w*2 + (lane/8)%2 : group*2 + lane/16;
            unsigned want = i/128*128u + r*128 + 16*(c ^ (r%8));
            if (host[i].base.a[group] != want || host[i].candidate.a[group] != want) {
                fprintf(stderr,"Mismatch BT=%d LAST=%d EXPF=%d enabled=%d i=%u group=%u\n",
                        int(BT),LAST,EXPF,int(Enabled),i,group);
                exit(3);
            }
            ++checked;
        }
    }
}

int main() {
    Pair *host = new Pair[n];
    Pair *device = nullptr;
#ifdef __CUDACC__
    CHECK(cudaMalloc(&device, n*sizeof(Pair)));
#endif
@@RUN@@
#ifdef __CUDACC__
    CHECK(cudaFree(device));
#endif
    delete[] host;
    printf("PASS %llu original/candidate addresses against CPU reference\n",checked);
}
'''

def render(args):
    before, after = inputs(args)
    if args.negative_control:
        assert after.count("bBase0 ^ 96u") == 1
        after = after.replace("bBase0 ^ 96u","bBase0 ^ 64u")
    combos = product([0,1], [16,32,48,64], [26,126,224,226,227], [0,1])
    calls="\n".join(f"    test<{bt},{last},{exp},{flag}>(host,device);" for bt,last,exp,flag in combos)
    return HEADER.replace("@@OLD@@",before).replace("@@NEW@@",after).replace("@@RUN@@", calls)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--build", choices=REVISIONS, default="351")
    parser.add_argument("--history", type=Path, help="optional checkout containing the base git object")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--compiler")
    parser.add_argument("--negative-control", action="store_true")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / ("addr.cu" if args.cuda else "addr.cpp")
        exe = tmp / "check"
        src.write_text(render(args))
        flags = ["-std=c++17", "-O2"]
        if args.cuda:
            flags += ["-gencode","arch=compute_86,code=sm_86","-gencode","arch=compute_90a,code=sm_90a"]
        else:
            flags += ["-Wall","-Wextra","-Werror"]
        compiler = args.compiler or ("nvcc" if args.cuda else "g++")
        subprocess.run([compiler,*flags,str(src),"-o",str(exe)],check=True)
        run = subprocess.run([str(exe)],capture_output=True,text=True)
        if args.negative_control:
            if run.returncode!=3 or "Mismatch BT=0 LAST=32 EXPF=226 enabled=1" not in run.stderr:
                raise RuntimeError("Bad offset was not caught as expected: "+run.stderr)
            print("PASS negative control caught wrong XOR constant")
        elif run.returncode or "PASS 74711040 " not in run.stdout:
            raise RuntimeError(run.stdout+run.stderr)
        else:
            print(run.stdout.strip())

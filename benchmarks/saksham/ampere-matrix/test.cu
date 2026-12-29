// Standalone synthetic precision and launch checks for two 128-column CUDA operations.
#include "baseline.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstdint>
#include <string>

using BF = __nv_bfloat16;
constexpr int C = 128;
constexpr size_t shared16 = baseline::triangleOutSmem<C,4,BF,16,BF>();
static_assert(shared16 == 19968 && shared16 == af2triout12::SMEM);
#define CHECK(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr, "line %d: %s: %s\n", __LINE__, #expr, cudaGetErrorString(e_)); exit(2); } } while (0)
#define REQUIRE(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(3); } } while (0)

template<class T>
struct Buffer {
    T *p;
    std::vector<T> h;
    static constexpr size_t pad = 256 / sizeof(T);
    Buffer(size_t n) : h(n + 2*pad) {
        memset(h.data(), 0xa5, bytes());
        CHECK(cudaMalloc(&p, bytes()));
        p += pad;
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CHECK(cudaFree(p - pad)); }
    T &operator[](size_t i) { return h.at(i + pad); }
    size_t bytes() const { return h.size() * sizeof(T); }
    void put() { CHECK(cudaMemcpy(p - pad, h.data(), bytes(), cudaMemcpyHostToDevice)); }
    void verify() {
        std::vector<T> v(h.size());
        CHECK(cudaMemcpy(v.data(), p - pad, bytes(), cudaMemcpyDeviceToHost));
        REQUIRE(!memcmp(h.data(), v.data(), bytes()));
    }
};

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static int signAt(size_t r, int k) {
    unsigned v = hash32(0x23412u + 64u * unsigned(r) + unsigned(k / 2));
    return ((v ^ unsigned(k)) & 1u) ? 1 : -1;
}
static bool huge(int mode, size_t r) { return mode == 2 && (r % 8 == 0 || r % 8 == 5); }
static bool bad(int mode, size_t r) { return mode == 3 && r % 7 == 0; }
static int sourceCol(int c) { return (73*c + 11) & 127; }
static int wSign(int c) { return ((c / 3) & 1) ? -1 : 1; }
static float initial(size_t r, int c) { return (int((r + 3*c) % 17) - 8) * 0.125f; }
static int scaleSign(int k) { return (k % 5 == 0) ? -1 : 1; }
static float bias(int c) { return ((c % 9) - 4) * 0.125f; }

struct Case {
    int L, P, mode;
    size_t n, m;
    Buffer<BF> x, orig, y;
    Buffer<half> gate, w16, w32;
    Buffer<float> scale, shift, b;
    Case(int size, int padded, int kind, uint32_t seed)
      : L(size), P(padded), mode(kind), n(size_t(L)*L), m(size_t(P)*P),
        x(m*C), orig(n*C), y(n*C), gate(m*C), w16(C*C), w32(C*C), scale(C), shift(C), b(C) {
        REQUIRE(P >= L && P % 8 == 0 && L > 0);
        auto rnd = [&seed](int unit) {
            seed = 1664525u * seed + 1013904223u;
            return (int(seed >> 22) - 512) / float(unit);
        };
        for (int c=0; c<C; ++c) {
            scale[c] = kind ? float(scaleSign(c)) : 1.0f + rnd(1024);
            shift[c] = kind ? 0.0f : rnd(2048);
            b[c] = kind ? bias(c) : rnd(1024);
            for (int k=0; k<C; ++k) {
                half v = __float2half_rn(kind ? float((sourceCol(c) == k) ? wSign(c) : 0) : rnd(4096));
                w16[(c / 16 * C + k)*16 + c % 16] = v;
                w32[(c / 32 * C + k)*32 + c % 32] = v;
            }
        }
        for (size_t i=0; i<m; ++i) {
            bool live = int(i/P) < L && int(i%P) < L;
            size_t r = (i/P)*L + i%P;
            for (int k=0; k<C; ++k) {
                float a = NAN, g = NAN;
                if (live) {
                    a = kind ? signAt(r,k) * (huge(kind,r) ? 0x1p96f : 1.f) : rnd(256);
                    if (bad(kind,r) && k == int(r % C)) a = (r % 2) ? NAN : INFINITY;
                    g = kind ? 0.f : rnd(64);
                    orig[r*C+k] = __float2bfloat16_rn(kind ? initial(r,k) : rnd(512));
                }
                x[k*m+i] = __float2bfloat16_rn(a);
                gate[i*C+k] = __float2half_rn(g);
            }
        }
        x.put(); orig.put(); gate.put(); w16.put(); w32.put(); scale.put(); shift.put(); b.put();
        y.put();
        // Pageable host uploads may still be in flight when the nonblocking stream starts.
        CHECK(cudaDeviceSynchronize());
    }
    void verify() {
        x.verify(); gate.verify(); orig.verify(); w16.verify(); w32.verify(); scale.verify(); shift.verify(); b.verify();
    }
    void reset(cudaStream_t s) {
        CHECK(cudaMemcpyAsync(y.p, orig.p, n*C*sizeof(BF), cudaMemcpyDeviceToDevice,s));
    }
    void launch(int tile, cudaStream_t s) {
        if (tile==16) {
            baseline::triangleOutK<C,4,BF,16,BF,true,BF,4,half><<<unsigned(m/64),128,shared16,s>>>(
                x.p, scale.p, shift.p, w16.p, gate.p, reinterpret_cast<float*>(y.p), L, P, b.p);
        } else {
            af2triout12::launchF16(x.p, scale.p, shift.p, w32.p, gate.p, y.p, L, P, b.p, s);
        }
        CHECK(cudaPeekAtLastError());
    }
    std::vector<uint16_t> read(cudaStream_t s) {
        CHECK(cudaStreamSynchronize(s));
        std::vector<uint16_t> v(n*C);
        CHECK(cudaMemcpy(v.data(), y.p, n*C*2, cudaMemcpyDeviceToHost));
        uint8_t edge[512];
        CHECK(cudaMemcpy(edge, y.p - y.pad, 256, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(edge + 256, y.p + n*C, 256, cudaMemcpyDeviceToHost));
        for (auto byte : edge) REQUIRE(byte == 0xa5);
        return v;
    }
};

struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    Graph(Case &t, int tile, cudaStream_t s, int copies=1) {
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for (int i=0; i<copies; ++i) t.launch(tile,s);
        CHECK(cudaStreamEndCapture(s,&g));
        size_t num = 0;
        CHECK(cudaGraphGetNodes(g, nullptr, &num));
        REQUIRE(num == size_t(copies));
        std::vector<cudaGraphNode_t> nodes(num);
        CHECK(cudaGraphGetNodes(g, nodes.data(), &num));
        cudaKernelNodeParams p{};
        CHECK(cudaGraphKernelNodeGetParams(nodes.front(), &p));
        REQUIRE(p.gridDim.x == t.m/64 && p.blockDim.x == 128 && p.sharedMemBytes == 19968);
        static bool seen[2]{};
        if (!seen[tile/32]) {
            cudaFuncAttributes a{};
            int blocks = -1;
            CHECK(cudaFuncGetAttributes(&a,p.func));
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,p.func,128,19968));
            fprintf(stderr,"tile=%d binary=%d virtual=%d regs=%d static=%zu local=%zu blocks=%d\n",
                    tile, a.binaryVersion,a.ptxVersion,a.numRegs,a.sharedSizeBytes,a.localSizeBytes,blocks);
            REQUIRE(a.binaryVersion == 86 && a.ptxVersion == 86 && a.numRegs > 4 && a.numRegs <= 128 && blocks >= 4);
            seen[tile/32] = true;
        }
        CHECK(cudaGraphInstantiate(&exec,g,0));
    }
    Graph(const Graph&) = delete;
    ~Graph() { CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(g)); }
    void run(cudaStream_t s) { CHECK(cudaGraphLaunch(exec,s)); }
};

static uint64_t digest(const std::vector<uint16_t>& v) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (auto u : v) h = (h ^ u) * 0x100000001b3ull;
    return h;
}

static std::vector<uint16_t> collect(Case& t, int tile, cudaStream_t s) {
    t.reset(s); t.launch(tile,s);
    auto v = t.read(s);
    Graph g(t,tile,s);
    for (int pass=0; pass<2; ++pass) {
        t.reset(s); g.run(s);
        auto other = t.read(s);
        if (v != other) {
            size_t i = std::mismatch(v.begin(),v.end(),other.begin()).first - v.begin();
            fprintf(stderr, "L=%d P=%d mode=%d tile=%d replay=%d index=%zu eager=%04x graph=%04x\n",
                    t.L,t.P,t.mode,tile,pass,i,unsigned(v[i]),unsigned(other[i]));
            exit(4);
        }
    }
    t.verify();
    return v;
}

static void check(int l, int p, int kind, uint32_t seed, cudaStream_t s) {
    Case t(l,p,kind,seed);
    auto v = collect(t,16,s);
    auto w = collect(t,32,s);
    size_t diff=0, error=0, nf=0;
    for (size_t i=0; i<w.size(); ++i) {
        size_t r=i/C; int c=i%C;
        bool nanB = (v[i]&0x7fff) > 0x7f80, nanT = (w[i]&0x7fff) > 0x7f80;
        bool mismatch = v[i] != w[i];
        bool fail = mismatch && !huge(kind,r) && !bad(kind,r);
        if (bad(kind,r)) {
            ++nf;
            fail |= !nanB || !nanT;
        } else {
            fail |= (w[i]&0x7fff) >= 0x7f80 || (v[i]&0x7fff) >= 0x7f80;
            if (kind) {
                int k=sourceCol(c);
                float z = float(wSign(c)*scaleSign(k)*signAt(r,k));
                float val = initial(r,c) + 0.5f * (z + bias(c));
                float old = huge(kind,r) ? initial(r,c) + 0.5f*bias(c) : val;
                fail |= w[i] != __bfloat16_as_ushort(__float2bfloat16_rn(val));
                fail |= v[i] != __bfloat16_as_ushort(__float2bfloat16_rn(old));
            }
        }
        if (fail && error < 3) {
            fprintf(stderr, "L=%d P=%d kind=%d row=%zu col=%d baseline=%04x test=%04x\n",
                    l,p,kind,r,c,unsigned(v[i]),unsigned(w[i]));
        }
        diff += mismatch;
        error += fail;
    }
    printf("%d,%d,%d,%u,%zu,%zu,%zu,%zu,%016llx,%016llx\n",
        l,p,kind,seed,w.size(),diff,nf,error,(unsigned long long)digest(v),(unsigned long long)digest(w));
    fflush(stdout);
    REQUIRE(error == 0);
}

static void runChecks(cudaStream_t s) {
    printf("L,padded,mode,seed,words,different,nan_words,errors,hash16,hash32\n");
    for (int l=1; l<=33; ++l)
        for (int kind=0; kind<4; ++kind)
            check(l, (l+7)/8*8, kind, uint32_t(13579+l), s);
    for (int l: {7,16,31,47,63,64,65,71,95,96,111,127,128,129,193,255,257,320,385,400}) {
        for (int kind=0;kind<(l<=71?4:1);++kind)
            check(l,(l+31)/32*32,kind,uint32_t(24680+l),s);
    }
}

static void timings(int l, int flip, cudaStream_t s) {
    constexpr int copies = 8;
    Case t(l,(l+31)/32*32,0,987654u+l);
    Graph a(t,16,s,copies), b(t,32,s,copies);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    auto timeOne = [&](Graph &g) {
        t.reset(s);
        CHECK(cudaEventRecord(start,s));
        g.run(s);
        CHECK(cudaEventRecord(stop,s)); CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,start,stop)); REQUIRE(ms>0);
        return ms * 1000.0 / copies;
    };
    auto equal = [&]() {
        timeOne(a); auto v = t.read(s);
        timeOne(b); auto w = t.read(s);
        REQUIRE(v == w);
    };
    equal();
    for(int i=0;i<6;++i) { timeOne(a); timeOne(b); }
    printf("L,padded,block,slot,tile,us_per_launch\n");
    for(int i=0;i<12;++i) {
        for (int j=0;j<4;++j) {
            bool swap = bool(i%2) ^ bool(flip) ^ (j==1 || j==2);
            double us = timeOne(swap ? b : a);
            printf("%d,%d,%d,%d,%d,%.6f\n",t.L,t.P,i,j,swap?32:16,us);
        }
    }
    equal(); t.verify();
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
}

int main(int argc,char**argv) {
    CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,0));
    REQUIRE(prop.major == 8 && prop.minor == 6);
    REQUIRE(!af2triout12::ready8x(0,80));
    REQUIRE(!af2triout12::ready8x(0,89));
    REQUIRE(af2triout12::ready8x(0,86));
    CHECK(cudaPeekAtLastError());
    cudaStream_t s{};
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    if (argc==1) runChecks(s);
    else {
        REQUIRE(argc==3);
        int l=atoi(argv[1]), flip=atoi(argv[2]);
        REQUIRE((l==128 || l==257 || l==400 || l==600 || l==800) && (flip==0 || flip==1));
        timings(l,flip,s);
    }
    CHECK(cudaStreamDestroy(s));
    return 0;
}

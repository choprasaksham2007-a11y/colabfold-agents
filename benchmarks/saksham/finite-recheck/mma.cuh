// A K=16 step. All A rows have only column 0 nonzero.
// B row 0 carries the term in a prefix of columns. Every other B row is zero.
__device__ __forceinline__ void step(uint32_t& c0, uint32_t& c1, int tile8, int count, bool negative) {
    const unsigned lane = threadIdx.x;
    const unsigned a = (lane%4 == 0) ? 0x5400u : 0u; // {64, 0}
    const unsigned b = (8 * tile8 + int(lane/4) < count && lane%4 == 0) ?
                         (negative ? 0xd400u : 0x5400u) : 0u;
    const unsigned z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%2,%3,%3}, {%4,%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(z), "r"(b));
}

// Verify the two rounded stages independently in each lane, including the zero-seeded
// path that cancels the two products before adding the bias.
__device__ void probe(int low, int count, uint32_t (&fragment)[16]) {
    const uint32_t start = __half_as_ushort(__float2half_rn(float(low))) * 0x10001u;
    const bool negative = low < 0;
    const bool overflow = low <= -61440 || low >= 61440;
    const uint32_t inf = negative ? 0xfc00u : 0x7c00u;
    const uint32_t maxF = negative ? 0xfbffu : 0x7bffu;
    for (int j=0; j<8; j++) {
        uint32_t x=0, y=0, a=start, b=start;
        step(x,y,j,count,negative);
        step(a,b,j,count,negative);
        const uint32_t phase1=a, phase1b=b;
        step(x,y,j,count,!negative);
        step(a,b,j,count,!negative);
        bool ok = (x==0 && y==0 && a==b && phase1==phase1b);
        for (int h=0;h<2;h++) {
            const bool hit = j*8 + 2*int(threadIdx.x%4) + h < count;
            uint32_t expected1 = hit ? (overflow ? inf : maxF) : start & 0xffffu;
            uint32_t expected2 = hit && overflow ? inf : start & 0xffffu;
            ok &= ((phase1>>(16*h)) & 0xffffu) == expected1;
            ok &= ((a>>(16*h)) & 0xffffu) == expected2;
        }
        if (!__all_sync(~0u,ok)) asm volatile("trap;");
        fragment[2*j]=a;
        fragment[2*j+1]=b;
    }
}

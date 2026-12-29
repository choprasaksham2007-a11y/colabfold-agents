#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
using std::size_t;
using U=unsigned long long;
struct Index { unsigned x; };
using float4=std::array<uint32_t,4>;
// FUNCTION
static void decisions() {
    unsigned eligible=0;
    // Bits span the explicit fast path, capture state and the two common fallback readers.
    for(unsigned w=0;w<(1u<<16);w++) {
        auto bit=[&](int b){return bool(w & (1u<<b));};
        const bool want=bit(0), capture=bit(1), usePre=bit(2), preG=bit(3), half=bit(4);
        const bool gn=bit(5),gr=bit(6),shard=bit(7),split=bit(8),raw=bit(9),stage=bit(10);
        const bool tokenMerge=bit(11),atomMerge=bit(12),window=bit(13),fork=bit(14),pdl=bit(15);
        const bool selected=want && capture && usePre && preG && half && gn && gr &&
                !shard && !split && !raw && !stage && !tokenMerge && !atomMerge;
        const bool taps=!capture, norm=!usePre, merge=tokenMerge;
        const bool proj=!(half && (usePre && preG) && gn && !split);
        const bool phase1=fork && proj, phase2=!fork && proj;
        // Window selects the scalar addressing scheme. PDL changes only the launch mechanism.
        const bool mayRead=taps||norm||merge||phase1||phase2;
        if(selected) { ++eligible; assert(!mayRead); }
        unsigned req=(1u<<7)-1; // enabled, capture, usePre, preG, half, gn, gr
        assert(selected==((w&8191)==req));
        if(w==req){assert(!window && !fork && !pdl);}
        if(w==req-(1u<<3) || w==req+(1u<<11) || w==req-(1u<<4))assert(mayRead&&!selected);
    }
    assert(eligible==8);
}
int main(){
    decisions();
    const std::vector<int> idx={3,0,2,1};
    const float levels[]={1.25f,2.5f,-23.f,713.f};
    const U base=0x100000007ull, normal=11059200ull, raw=5529600ull;
    const float4 poison={0xdeadbeefu,0xdeafbeefu,0xdeadbeefu,0xfeedbeefu};
    uint64_t runs=0,items=0,bytes=0;
    const size_t sizes[]={0,1,2,7,31,32,33,64,127,128,129,255,256,257,511,512,513,999,1024,1025};
    for(size_t a:sizes) for(size_t b:sizes){
        if(!a&&!b)continue;
        std::vector<float4> src(4*a), src2(4*b);
        for(unsigned j=0;j<src.size();++j)src[j]={j,j*5,j*7,j*11};
        for(unsigned j=0;j<src2.size();++j)src2[j]={~j,j*13,j*17,j*19};
        const unsigned sep=3,blocks=unsigned((std::max(a,b)+255)/256);
        for(int i=0;i<4;i++)for(int slot:{-1,0,2})for(int stride:{0,211})for(bool levelsOn:{false,true})for(bool omit:{false,true}){
            std::vector<float4> dst(a+2,poison),dst2(b+2,poison);
            U off[4]={0xabcdef,0,0,0xfedcba};
            float level=7.f;
            for(unsigned blk=0;blk<sep+blocks;++blk) for(unsigned th=0;th<256;++th)
                copyTest({blk},{256},{th},idx.data(),i,sep,&level,levelsOn?levels:nullptr,
                         dst.data()+1,omit?nullptr:src.data(),omit?0:a,dst2.data()+1,src2.data(),b,
                         normal,raw,slot,base,2,stride,off+1);
            const int s=idx[i];
            U row=slot<0?s:slot;
            if(stride)row=slot<0?base+U(std::max(s-2,0)*stride):U(slot*stride);
            assert(off[0]==0xabcdef && off[3]==0xfedcba);
            assert(off[1]==normal*row && off[2]==raw*row);
            assert(level==(levelsOn?levels[s]:7.f));
            assert(dst.front()==poison&&dst.back()==poison&&dst2.front()==poison&&dst2.back()==poison);
            for(size_t t=0;t<a;++t)assert(dst[t+1]==(omit?poison:src[s*a+t]));
            for(size_t t=0;t<b;++t)assert(dst2[t+1]==src2[s*b+t]);
            runs++;items+=a+b;
        }
    }
    assert(runs==399*4*3*2*2*2);
    for(int n=200;n<=1400;n+=200){
        // Count the actual threads entering the removed copy in every replay.
        uint64_t visits=0;
        for(int step=1;step<=199;step++)
            for(int thread=0;thread<((n*768/4+255)/256)*256;thread++)
                visits+=thread<n*384/4;
        const auto removed=visits*sizeof(float4)*2;
        assert(removed==uint64_t(n)*384*199*8);
        std::printf("N %d, avoided logical bytes %llu\n",n,U(removed));bytes+=removed;
    }
    std::printf("PASS 65536 flag tuples, %llu buffer cases, %llu vectors, %llu bytes over seven examples\n",U(runs),U(items),U(bytes));
}

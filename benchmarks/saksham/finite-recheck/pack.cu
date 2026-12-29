// Standalone 16-bit packing test. The pinned function contains no matrix instructions.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>

#define CK(x) do { auto rc=(x); if(rc!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(rc));exit(2);} } while(0)
#define TEST(x) do { if(!(x)){fprintf(stderr,"line %d %s\n",__LINE__,#x);exit(3);} } while(0)

#define SPSW_SM90 1
// REPACK
#undef SPSW_SM90

template<class T> struct Dev {
    T* p;
    size_t n;
    explicit Dev(size_t count) : n(count) { CK(cudaMalloc(&p,n*sizeof(T))); }
    ~Dev() { CK(cudaFree(p)); }
    Dev(const Dev&) = delete;
    void put(const void* src) { CK(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void get(void* dst) { CK(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost)); }
    void init() { CK(cudaMemset(p,0xa5,n*sizeof(T))); }
};

int main() {
    constexpr int heads=2, maxlen=2048, maxcols=heads*128*maxlen;
    std::vector<uint16_t> input(maxcols);
    for (int h=0;h<heads;h++) for (int r=0;r<128;r++) for (int k=0;k<maxlen;k++) {
        unsigned v=unsigned((r/2)*maxlen+k);
        input[(h*128+r)*maxlen+k]=(r&1) ? 0x7c00u :
            uint16_t((v*46349u+1327u) ^ (h ? 0xa5a5u : 0));
    }
    Dev<half> in(input.size());
    in.put(input.data());
    Dev<uint32_t> flags(heads*32),out(heads*32*2048),mask(heads*32*128),bad(heads);
    std::vector<uint32_t> words(out.n),map(mask.n),tags(flags.n),check(bad.n);
    std::array<bool,65536> seen{};
    size_t examined=0,masked=0,active=0,nonfinite=0,inactive=0,oob=0;
    std::vector<int> lengths;
    for(int t=1;t<32;++t) lengths.push_back(64*t-(t*31%64));
    for(int tail=1;tail<=64;++tail) lengths.push_back(31*64+tail);
    for(int n:lengths) {
        const int tiles=(n+63)/64;
        for(int i=0;i<32;i++) {
            tags[i]=unsigned(i>=tiles);
            tags[32+i]=unsigned(i==tiles-1);
        }
        flags.put(tags.data());
        out.init(); mask.init(); bad.init();
        repackSmpToBiasWgK<<<dim3(tiles,heads),128>>>(in.p,flags.p,out.p,mask.p,bad.p,n,tiles);
        CK(cudaGetLastError());
        out.get(words.data()); mask.get(map.data()); bad.get(check.data());
        TEST(check[0]==0 && check[1]==1);
        for(int block=0;block<heads*32;++block) {
            for(int i=0;i<4096;++i) {
                const int thread=(i/8)%128;
                const int slot=8*(i/1024)+(i%8);
                const int row=(thread/32)*16+((thread%32)/4)+((slot/2)%2)*8;
                const int col=(slot/4)*8+(thread%4)*2+slot%2;
                const int k=(block%tiles)*64+col;
                const uint32_t w=words[block*2048+i/2];
                const unsigned got=(w>>((i%2)*16))&65535u;
                const uint32_t bits=map[block*128+thread];
                if(block>=heads*tiles) {
                    TEST(got==0xa5a5 && bits==0xa5a5a5a5u);
                    continue;
                }
                const bool bit=(bits>>slot)&1u;
                if(row>=2*tiles) {
                    TEST(got==0xa5a5 && !bit);
                    ++inactive;
                    continue;
                }
                const unsigned x=input[((block/tiles)*128+2*row)*maxlen+k];
                const bool miss=k>=n;
                const bool neg=x==0xfc00;
                const bool finite=(x&0x7c00u)!=0x7c00u;
                TEST(bit==(neg || miss));
                TEST(got==((miss || !finite) ? 0u : x));
                if(!miss) seen[x]=true;
                ++examined;
                masked+=neg && !miss;
                oob+=miss;
                active+=finite && !miss;
                nonfinite+=!finite && !neg && !miss;
            }
        }
    }
    for(bool present:seen) TEST(present);
    TEST(examined==masked+active+nonfinite+oob);
    TEST(lengths.size()==95);
    printf("lengths %zu heads %d bit_patterns 65536 examined %zu finite %zu negative_inf %zu other_nonfinite %zu oob %zu inactive %zu\n",
           lengths.size(),heads,examined,active,masked,nonfinite,oob,inactive);
}

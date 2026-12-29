// CPU-only symbolic output stores and overflow predicates, PR 1113 1695261d.
// No input data, matrix multiplication, GPU launch or application dependencies.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::array;
using std::uint32_t;
using std::vector;
using Pair = array<int, 2>;
using Word = array<int, 4>;
using Bytes = array<int, 8>;
using Count = std::uint64_t;
static std::string fault;
static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
static uint32_t carry(uint32_t x) {
    return (x & 0x7c007c00u) + 0x04000400u;
}
static uint32_t report(uint32_t x, uint32_t initial) {
    return (x & 0x80008000u) ? initial | 0x20u : initial;
}
static bool bad(unsigned h) { return (h & 0x7fffu) > 0x7bffu; }
static void half_bits() {
    Count checked=0;
    for (unsigned i=0;i<65536;++i)
        for (unsigned k: {0u,0x7bffu,0xfc00u,0x7e01u})
            for (int pos=0;pos<2;++pos) {
                unsigned a=pos?i:k, b=pos?k:i;
                unsigned packed=a+(b<<16);
                unsigned bits=carry(packed);
                check(bool(bits&0x8000u)==bad(a) && bool(bits&0x80000000u)==bad(b),"carry");
                check(report(bits,0x41u)==(bad(a)||bad(b)?0x61u:0x41u),"preserve bits");
                ++checked;
            }
    check(report(carry(0x7c000000u),0)==0x20u,"CTA 0 lane 0 force");
    std::cout<<"Packed halves verified "<<checked<<'\n';
}
static int permute32(int physical) {
    int k=physical&31;
    return (physical&~31) | ((k&6)<<2) | ((k>>3)<<1) | (k&1);
}
static int tag(int row,int channel) {
    return 1+3072*row+channel;
}
static void put(vector<int>& a,int ix,int value) {
    check(ix>=0 && static_cast<std::size_t>(ix)<a.size(),"out of bounds");
    check(a[ix]==-1,"overlap");
    a[ix]=value;
}
static void put8(vector<int>& a,int ix,const Bytes& data) {
    check((ix&7)==0,"misaligned store");
    for(int i=0;i<8;++i) put(a,ix+i,data[i]);
}
static Word perm(Word x,Word y,unsigned sel) {
    Word w{};
    for (int k=0;k<4;++k) {
        unsigned b=(sel>>(4*k))&15;
        check(b<8,"invalid selector");
        w[k]=b<4 ? x[b] : y[b-4];
    }
    return w;
}
struct Totals {
    Count cases=0, live=0, pad=0, vzero=0, vskip=0, crossed=0, masked=0, checked=0;
};
static void row_flags(bool guard, bool live, Totals& counts, int side) {
    // Each side checks one parity of the 48 packed accumulator registers.
    // Check all 24 pair positions in a lane for both possible half locations.
    unsigned actual=0;
    for (int j=side;j<48;j+=2) {
        uint32_t injected=((j>>1)&1) ? 0xfc00u : 0x7e010000u;
        if (guard) actual|=carry(injected);
        counts.checked+=live;
        counts.masked+=!live;
    }
    check(report(actual,0x04u)==(live?0x24u:0x04u),"nonfinite row predicate");
    check(guard==live,"row domain");
}
static void simulate(int n, int samples, int sms, Totals& totals) {
    const int rows=n*samples, M=((rows+15)/16)*16, liveM=std::min(rows,M);
    const int nT64=(n+63)/64, U=(M+63)/64;
    const bool cont=(n%16)==0;
    const int UV=cont?(rows+63)/64:samples*nT64;
    const int per=std::min(sms/16,(U+2)/3);
    const int perV=std::min((sms-12*per)/4,(UV+2)/3);
    const int grid=12*per+4*perV;
    check(rows>=2049 && (M+191)/192>=16 && grid<=sms && perV>0 && per>0,"launch");
    const int hstr=nT64*3072;
    vector<int> qk(M*2048,-1),gate(M*768,-1),v(samples*16*hstr,-1);
    vector<int> seen(12*U+4*UV,0);
    Count before=totals.live;
    for(int bid=0;bid<grid;++bid) {
        const bool vt=bid>=12*per;
        const int local=vt?bid-12*per:bid;
        const int width=vt?perV:per;
        const int strip=local/width, sj=local-strip*width;
        const int col=vt?8+strip:(strip<8?strip:strip+4);
        const int n0=192*col,limit=vt?UV:U;
        const bool sampleUnits=vt&&!cont;
        for(int wg=0;wg<3;++wg) {
            int issue=sj+wg*width;
            for(int ub=sj;ub+wg*width<limit;ub+=3*width,issue+=3*width) {
                const int un=ub+wg*width;
                check(un==issue,"issuer mismatch");
                const int id=vt?12*U+strip*UV+un:strip*U+un;
                check(++seen.at(id)==1,"unit overlap");
                int origin=64*issue;
                if(sampleUnits) origin=(issue/nT64)*n+64*(issue%nT64);
                for(int wiw=0;wiw<4;++wiw) {
                    int smp=0,tg=0;
                    const int row=64*un+16*wiw;
                    if(vt) {
                        if(sampleUnits){smp=un/nT64; tg=64*(un%nT64)+16*wiw;}
                        else {smp=row/n;tg=row-smp*n;}
                        if(smp>=samples||tg>=n) continue;
                    }
                    for(int lane=0;lane<32;++lane) {
                        const int g=lane>>2, tig=lane&3;
                        const int r0=row+g;
                        auto reg = [&](int idx,int l)->Pair {
                            int r=origin+16*wiw+(l>>2)+8*(idx%2);
                            int start=8*(idx/2)+2*(l&3);
                            Pair a{};
                            for(int b=0;b<2;++b) {
                                int phys=n0+start+b;
                                a[b]=tag(r,vt?phys:permute32(phys));
                            }
                            return a;
                        };
                        if(vt) {
                            for(int side=0;side<2;++side) {
                                int tok=tg+g+8*side;
                                int r=origin+16*wiw+g+8*side;
                                bool ok=tok<n;
                                bool live=r>=smp*n&&r<(smp+1)*n;
                                if(!live && r<rows) ++totals.crossed;
                                row_flags(fault=="v-flat"?r<rows:ok,live,totals,side);
                            }
                            auto pack=[&](int l,int j)->Word {
                                Pair low=reg(2*j,l),high=reg(2*j+1,l);
                                int tok=tg+(l>>2);
                                if(tok>=n) low={0,0};
                                if(tok+8>=n) high={0,0};
                                return {low[0],low[1],high[0],high[1]};
                            };
                            unsigned sel=(g&1)?0x3715u:0x6240u;
                            bool pad=(tg+16>=n)&&!(tg&16);
                            int base=(smp*16+(col-8)*4)*hstr+(tg>>6)*3072+((tg>>4)&3)*128
                                       +(4*(2*tig+(g&1))+(g>>1))*4;
                            for(int j=0;j<24;++j) {
                                const Word x=pack(lane,j),y=pack(lane^(fault=="shuffle"?0:4),j);
                                const Word w=perm(x,y,sel);
                                int dst=base+(j/6)*hstr+(j%6)*512;
                                for(int k=0;k<4;++k) {
                                    put(v,dst+k,w[k]);
                                    if(pad) put(v,dst+128+k,0);
                                }
                            }
                        } else {
                            for(int side=0;side<2;++side) {
                                const int r=r0+8*side;
                                bool guard=r<(fault=="padded"?M:liveM);
                                row_flags(guard,r<rows,totals,side);
                                if(r>=M) continue;
                                auto octet=[&](int gg)->Bytes {
                                    Bytes out{};
                                    for(int z=0;z<4;++z) {
                                        Pair ab=reg(8*gg+side+2*z,lane);
                                        out[2*z]=ab[0];
                                        out[2*z+1]=ab[1];
                                    }
                                    return out;
                                };
                                if(col<8) {
                                    const bool q=n0<768,lo=tig<2;
                                    const int cc0=n0-(q?0:768)+8*tig;
                                    const int base=r*2048+(q?0:1024);
                                    for(int t=0;t<2;++t) {
                                        int ofs[3];Bytes block[3];
                                        for(int j=0;j<3;++j) {
                                            int gg=3*t+j,cc=cc0+32*gg;
                                            int q6=cc>>3,h=q6/6,d=(q6-6*h)*8;
                                            ofs[j]=h*64+d;
                                            block[j]=octet(gg);
                                            if(q) for(int b=0;b<8;++b) {
                                                int biasWord=((cc-n0)>>1)+b/2;
                                                check(biasWord>=0&&biasWord<96,"bias range");
                                                check(tag(r,n0+2*biasWord+(b&1))==block[j][b],"bias association");
                                            }
                                        }
                                        const int hA=ofs[0]-tig*8,hB=ofs[2]-16-tig*8;
                                        put8(qk,base+ofs[0],block[0]);
                                        put8(qk,base+(lo?ofs[2]:ofs[1]),lo?block[2]:block[1]);
                                        put8(qk,base+(lo?ofs[1]:hA+48+(tig-2)*8),lo?block[1]:Bytes{});
                                        put8(qk,base+(lo?hB+48+tig*8:ofs[2]),lo?Bytes{}:block[2]);
                                    }
                                } else {
                                    for(int gg=0;gg<6;++gg) {
                                        Bytes values=octet(gg),word{};
                                        for (int b=0;b<8;b+=4) {
                                            Word first{values[b],-2,values[b+1],-2};
                                            Word next{values[b+2],-2,values[b+3],-2};
                                            Word packed=perm(first,next,0x6420u);
                                            std::copy(packed.begin(),packed.end(),word.begin()+b);
                                        }
                                        put8(gate,r*768+n0-2304+tig*8+gg*32,word);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for(int x:seen) check(x==1,"missing unit");
    for(int r=0;r<M;++r) {
        for(int m=0;m<2;++m) for(int h=0;h<16;++h) for(int d=0;d<64;++d) {
            int value=qk[r*2048+m*1024+h*64+d];
            if(d>=48) {check(value==0,"Q/K pad"); ++totals.pad;}
            else {
                check(value==tag(r,m*768+h*48+d),"Q/K misplaced");
                totals.live+=r<rows;
            }
        }
        for(int c=0;c<768;++c) {
            check(gate[r*768+c]==tag(r,2304+c),"gate misplaced");
            totals.live+=r<rows;
        }
    }
    for(int sample=0;sample<samples;++sample) for(int t=0;t<nT64*64;++t) {
        int tt=t&63;
        int pos=((tt>>4)&3)*128+((tt&6)<<1)+((tt&8)>>2)+(tt&1);
        for(int c=0;c<768;++c) {
            int d=c%48;
            int rd=((sample*16+c/48)*nT64+t/64)*3072+(d/8)*512+(d%8)*16+pos;
            int value=v[rd];
            if(t<n) {
                check(value==tag(sample*n+t,1536+c),"V misplaced");
                ++totals.live;
            } else if(t<((n+31)/32)*32) {
                check(value==0,"V missing zero"); ++totals.vzero;
            } else {
                check(value==-1,"unexpected V write"); ++totals.vskip;
            }
        }
    }
    check(totals.live-before==static_cast<Count>(rows)*3072,"live total");
    ++totals.cases;
    std::cout<<n<<','<<samples<<','<<sms<<','<<rows<<','<<M<<','<<U<<','<<UV<<','<<per<<','<<perV<<','<<totals.live-before<<'\n';
}
int main(int argc,char** argv) {
    fault=argc>1?argv[1]:"";
    try {
        half_bits();
        Totals totals;
        std::cout<<"n,samples,sms,liveM,M,U,UV,per,perV,live_outputs\n";
        if(fault=="range") {
            for(int n=577;n<=640;++n) simulate(n,5,132,totals);
        } else {
            for(int n: {641,639,640,600,800,1000,1200,1400,627,653,656,672,688,704})
                for(int sms: {114,132}) simulate(n,5,sms,totals);
            for(int n:{3071,3072,3073}) simulate(n,1,132,totals);
        }
        check(totals.checked*2==totals.live,"checked accumulator count");
        std::cout<<"PASS cases="<<totals.cases<<" live="<<totals.live<<" checked_pairs="<<totals.checked
                 <<" excluded_pairs_in_active_warps="<<totals.masked<<" cross_sample_lane_rows="<<totals.crossed
                 <<" QK_zero="<<totals.pad<<" V_zero="<<totals.vzero<<" V_untouched="<<totals.vskip<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"FAILED: "<<e.what()<<'\n';
        return 2;
    }
}

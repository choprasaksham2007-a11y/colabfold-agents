"""Extract isolated C351 mask readers and bit selection into a synthetic fixture."""
from pathlib import Path
import argparse
from hashlib import sha256
import os
import subprocess
import tempfile

BASE = '52f2c2ede47b89fec5598a0c9b35d3c57df761a3'
ORIG = '0960ddcf502c100ac1509650f31a0dbbd8e66c6ea93c8b96b567999126a2d2af'
AFTER = 'eccb038040c7c0c7a30afab944a6d5ac1460ee1098bd58645ae174fa2113e8fa'


def section(text, start, end):
    pos = text.index(start)
    return text[pos:text.index(end,pos)]


def fragments(src):
    kernel = src[src.index(" streamRows8_4x4K(const __grid_constant__ Params p)"):]
    read = section(kernel, "  auto getItemMask =", "\n  };")+"\n  };"
    consume = section(kernel, "    auto applyLmMask =", "\n    };")+"\n    };"
    broadcast = "__shfl_sync(~0u, rdSpMeta(4 + qs), 0)"
    if consume.count(broadcast)!=1:
        raise ValueError("Changed mask broadcast")
    # The only input to the extracted bit logic is the already broadcast word.
    consume = consume.replace(broadcast,"word").replace(" __attribute__((always_inline))","")
    return read,consume


def build(repo,history,negative):
    filename="af3/src/flash90.cuh"
    old=subprocess.check_output(["git","-C",str(history or repo),"show",BASE+":"+filename]).decode()
    new=(repo/filename).read_text(encoding="utf-8")
    if sha256(old.encode()).hexdigest()!=ORIG or sha256(new.encode()).hexdigest()!=AFTER:
        raise ValueError("Header revision mismatch")
    kernel=old[old.index(" streamRows8_4x4K(const __grid_constant__ Params p)"):]
    fill=section(old,"inline void fillItemDiv(", "\n}")+"\n}"
    deal=section(kernel,"    const bool deal800 = LAST == 32 && qt1 == 13", "\n")
    setup=section(kernel,"      const int p8tPer = 2 * (qt1 / 4) + 1;", "\n      ++V8T_LAUNCHES;")
    mapping=section(kernel,"    if constexpr (P8T) {\n      const int qF", "\n    if constexpr (P8) {")
    mapping=mapping.replace("__umulhi(","umulhi(")
    assert "ps.tailHA = 76;" in setup and "return true;" in mapping and "isPair = (kd == nQ)" in mapping
    gate=section(new,"  constexpr bool P8T_MASK = ",";").split(" = ",1)[1]
    heads=HEADER.replace("@FILL@",fill).replace("@DEAL@",deal).replace("@SETUP@",setup).replace("@MAP@",mapping)
    heads=heads.replace("@GATE@",gate)
    bits=[]
    for prefix,src in (("orig",old),("prop",new)):
        read,consume=fragments(src)
        if prefix=="prop" and negative=="word":
            assert read.count("if (nq > 3 && qt0 + 3 < qt1)")==2
            read=read.replace("if (nq > 3 && qt0 + 3 < qt1)", "if (nq > 4 && qt0 + 3 < qt1)",1)
        if prefix=="prop" and negative=="bit":
            assert consume.count("lmMask >> tig :")==1
            consume=consume.replace("lmMask >> tig :", "lmMask >> (tig ^ 1) :")
        bits.append(CORE.replace("@TAG@",prefix).replace("@READ@",read).replace("@CONSUME@",consume))
    text=heads+''.join(bits)+HARNESS
    assert '@' not in text
    return text


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo',type=Path)
    cli.add_argument('--history',type=Path)
    cli.add_argument('--seed',type=int,default=1181)
    cli.add_argument('--negative',choices=['bit','word'])
    opts=cli.add_mutually_exclusive_group()
    opts.add_argument('--cuda',action='store_true')
    opts.add_argument('--sanitize',action='store_true')
    args=cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    text=build(args.repo,args.history,args.negative)
    with tempfile.TemporaryDirectory() as td:
        source=Path(td)/("test.cu" if args.cuda else "test.cpp")
        source.write_text(text)
        exe=source.with_suffix(".exe" if os.name=="nt" else ".out")
        flags=["g++","-Wall","-Wextra","-Werror","-Wno-unknown-pragmas"]
        if args.cuda:
            flags=["nvcc","-gencode","arch=compute_86,code=sm_86",
                   "-gencode","arch=compute_90a,code=sm_90a"]
        if args.sanitize:
            flags+=["-fsanitize=address,undefined","-fno-sanitize-recover=all","-D_GLIBCXX_ASSERTIONS"]
        subprocess.run([*flags,"-std=c++17","-O2",str(source),"-o",str(exe)],check=True)
        result=subprocess.run([str(exe),str(args.seed)],text=True,capture_output=True)
        if args.negative:
            if result.returncode!=3 or (args.negative+" mismatch") not in result.stderr:
                raise ValueError(result)
            print("PASS rejected wrong",args.negative)
        elif result.returncode:
            raise ValueError(result)
        else:
            print(result.stdout.strip())


HEADER=r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ inline
#define CHECK(expr) do { auto ret=(expr); if (ret!=cudaSuccess) {fprintf(stderr,"%s\n",cudaGetErrorString(ret));exit(2);} } while(false)
#else
#define HD inline
#endif
#ifndef __CUDA_ARCH__
inline int bits32(uint32_t x){return __builtin_popcount(x);}
#define __popc bits32
#endif
struct Params {
  int rows, heads=4, items=0, tailP=0, tailHA=0, tailHB=0, fullWaves=0, tailG0=0;
  uint32_t invG=0, invQ=0, invF=0, invS=0, invH=0, invRg=0, rotMode=0;
  const uint32_t* qBias=nullptr;
};
struct Item { int q,row,head; bool pair; };
void lfExit(int x){exit(x);}
uint32_t umulhi(uint32_t a,uint32_t b){return uint32_t(uint64_t(a)*b>>32);}
@FILL@
void checkGate(){
    unsigned count=0,enabled=0;
    for(int AF3_FL8_P8T_MASK:{0,1}) for(int LAST:{16,32,48,64}) for(int EXPF=0;EXPF<300;++EXPF)
    for(int QSL:{1,2}) for(unsigned flags=0;flags<64;++flags){
        const bool ROW_HEADS=flags&1u, SPLIT=flags&2u, PV8=flags&4u, V8T=flags&8u, PV8_E5=flags&32u;
        const bool gate=@GATE@;
        // 45 and 61 select the two BT values, which occupy bit 4.
        const bool want=AF3_FL8_P8T_MASK==1 && EXPF==227 && LAST==32 && QSL==2 && (flags==45 || flags==61);
        assert(gate==want);
        ++count;
        if(gate)++enabled;
    }
    assert(count==307200 && enabled==2);
    printf("PASS gate combinations=%u enabled=%u\n",count,enabled);
}
constexpr int BQ=64, LAST=32;
constexpr bool P8=true, P8T=true, SPARSE=true, ROW_HEADS=true;
void schedule(Params& ps,int qt1,int sms){
@DEAL@
@SETUP@
}
bool get(const Params& p,int qt1,int G,int k,int c,bool qOrdK,Item& job) {
    int& q0=job.q;
    int& row0=job.row;
    int& h=job.head;
    bool& isPair=job.pair;
    int heads=p.heads, triQ0=(qt1-3)*BQ;
@MAP@
    return false;
}
"""

CORE=r"""
template<bool P8T_MASK>
HD uint32_t @TAG@Read(Params p,int qt1,Item x){
    const int heads=p.heads, tiles=qt1;
    const int triQ0=(qt1-3)*BQ;
    auto isTri=[triQ0](bool pair,int q){return P8T && !pair && q>=triQ0;};
    (void)P8T_MASK;
@READ@
    return getItemMask(x.q,x.row,x.head,x.pair);
}
template<bool P8T_MASK,int START>
HD void @TAG@Bits(uint32_t (&data)[16],uint32_t word,int tig){
    (void)P8T_MASK;
@CONSUME@
    applyLmMask(data,std::integral_constant<int,START>{},std::integral_constant<int,8>{});
}
"""

HARNESS=r"""
struct Record { uint32_t before,off,on; };
HD Record readMask(Params p,int qt1,Item x){
    return {origRead<false>(p,qt1,x),propRead<false>(p,qt1,x),propRead<true>(p,qt1,x)};
}
struct Bits { uint32_t a[16],b[16],c[16]; };
HD uint32_t marker(uint32_t id,int j){return 0x12340000u ^ id ^ (j*0x9e3779b9u);}
HD Bits selectBits(uint32_t word,int lane,int first,uint32_t id) {
    Bits v;
    for(int j=0;j<16;++j)v.a[j]=v.b[j]=v.c[j]=marker(id,j);
    if(first){
        origBits<false,4>(v.a,word,lane);
        propBits<false,4>(v.b,word,lane);
        propBits<true,4>(v.c,word,lane);
    } else {
        origBits<false,0>(v.a,word,lane);
        propBits<false,0>(v.b,word,lane);
        propBits<true,0>(v.c,word,lane);
    }
    return v;
}
#ifdef __CUDACC__
__global__ void probeMasks(Params p,int qt1,const Item* v,int n,Record* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=readMask(p,qt1,v[i]);
}
__global__ void probeBits(const uint32_t* words,int n,Bits* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dst[i]=selectBits(words[i/8],i%4,(i/4)%2,i);
}
#endif
int checkBits(std::mt19937& rng){
    std::vector<uint32_t> words{0u,0xffffffffu};
    for(int j=0;j<32;++j){
        words.push_back(1u<<j);
        words.push_back(~(1u<<j));
    }
    for(int lane=0;lane<4;++lane)for(unsigned pattern=0;pattern<256;++pattern){
        uint32_t packed=0;
        for(int j=0;j<8;++j)if(pattern&(1u<<j))packed|=1u<<(4*j+lane);
        words.push_back(packed);
        words.push_back(packed | ~(0x11111111u<<lane));
    }
    for(int j=0;j<32768;++j)words.push_back(rng());
    int n=int(words.size()*8);
    std::vector<Bits> results(n);
#ifdef __CUDACC__
    Bits* out; uint32_t* in;
    CHECK(cudaMalloc(&out,n*sizeof(Bits)));
    CHECK(cudaMalloc(&in,words.size()*4));
    CHECK(cudaMemcpy(in,words.data(),words.size()*4,cudaMemcpyHostToDevice));
    probeBits<<<(n+255)/256,256>>>(in,n,out);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(results.data(),out,n*sizeof(Bits),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(in)); CHECK(cudaFree(out));
#else
    for(int i=0;i<n;++i)results[i]=selectBits(words[i/8],i%4,(i/4)%2,i);
#endif
    for(int i=0;i<n;++i){
        const Bits& got=results[i];
        uint32_t source=words[i/8];
        for(int pair=0;pair<8;++pair){
            bool inRange=(((i/4)%2)==0 || pair>=4);
            bool masked=inRange && ((source%16u)&(1u<<(i%4)));
            source/=16u;
            for(int j=2*pair;j<2*pair+2;++j){
                uint32_t want=masked?0xfc00fc00u:marker(i,j);
                if(got.a[j]!=want || got.b[j]!=want || got.c[j]!=want){
                    fprintf(stderr,"bit mismatch %d %d: %x, %x, %x vs %x\n",i,j,got.a[j],got.b[j],got.c[j],want);
                    return 3;
                }
            }
        }
    }
    printf("PASS bit words=%zu lane/range combinations=%d output positions=%d\n",words.size(),n,16*n);
    return 0;
}
int lengthOf(Item a,int qt1){return a.pair?2:(a.q/64+3==qt1?3:4);}
uint32_t oracle(const std::vector<uint32_t>& buf,int rows,int qt1,Item v){
    unsigned last=1u<<(qt1-1);
    if(v.row>=rows)return 7u|last;
    uint32_t value=last;
    for(int part=0;part<=(v.pair?1:0);++part){
        int row=v.row+4*part;
        if(row>=rows)continue;
        int group=buf[0]==2 ? row/4 : 0;
        for(int j=0;j<lengthOf(v,qt1);++j){
            unsigned i=16+128*group+32*v.head+(v.q/64)+j;
            assert(i<buf.size());
            value|=buf[i];
        }
        if(buf[1]&2u)for(int t=0;t<qt1;++t){
            int distance=abs(row/64-t);
            if(!distance || ((buf[1]&8u)&&distance==1))value|=1u<<t;
        }
    }
    uint32_t valid=2*last-1;
    value &= valid;
    unsigned required=buf[6]?2:3;
    unsigned count=0;
    for(uint32_t x=value;x;x&=x-1)++count;
    if(count<required)value|=(1u<<required)-1;
    return value&valid;
}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    checkGate();
    std::mt19937 rng((unsigned)strtoul(argv[1],nullptr,10));
    if(checkBits(rng))return 3;
    const int cap=18000;
    std::vector<uint32_t> masks(16+512*4*32);
    std::vector<Record> out(cap);
    unsigned long long cases=0,special=0,scheduled=0,padded=0,jobs=0,arrays=0;
#ifdef __CUDACC__
    Item* in; uint32_t* devMask; Record* devOut;
    CHECK(cudaMalloc(&in,cap*sizeof(Item)));
    CHECK(cudaMalloc(&devOut,cap*sizeof(Record)));
    CHECK(cudaMalloc(&devMask,masks.size()*4));
#endif
    std::vector<int> shapes;
    for(int n=785;n<=800;++n)shapes.push_back(n);
    for(int q:{5,9,17,21,25,29})shapes.push_back((q-1)*64+24);
    for(int n:shapes)for(int sms:{114,120,128,132})for(bool order:{false,true}){
        int tiles=(n+63)/64;
        Params p{n};
        schedule(p,tiles,sms);
        assert((p.tailHA!=0)==(n==800 && sms==132));
        std::vector<Item> items;
        std::vector<int> coverage((n+3)/4*4*tiles);
        for(int c=0;c<sms;++c)for(int k=0;k<=p.fullWaves+10;++k){
            Item v{};
            if(!get(p,tiles,sms,k,c,order,v))break;
            assert(v.row>=0 && v.row%4==0 && v.row<((n+7)/8)*8 && 0<=v.head && v.head<4);
            assert(v.q>=0 && v.q%64==0 && v.q/64+lengthOf(v,tiles)<=tiles);
            if(v.row>=n)++padded;
            for(int b=0;b<=(v.pair?1:0);++b){
                if(v.row+4*b>=n)continue;
                for(int s=0;s<lengthOf(v,tiles);++s){
                    size_t index=((v.row/4+b)*4+v.head)*tiles+v.q/64+s;
                    assert(index<coverage.size());
                    ++coverage[index];
                }
            }
            items.push_back(v);
        }
        assert(int(items.size())==p.items && items.size()<=cap);
        assert(std::all_of(coverage.begin(),coverage.end(),[](int seen){return seen==1;}));
        ++jobs;
        scheduled+=items.size();
#ifdef __CUDACC__
        CHECK(cudaMemcpy(in,items.data(),items.size()*sizeof(Item),cudaMemcpyHostToDevice));
#endif
        for(int mode:{1,2,9})for(int diag:{0,2,8,10})for(int min2:{0,1})for(int trial=0;trial<2;++trial){
            for(auto& m:masks)m=trial?((rng()&1)?(1u<<(rng()%tiles)):0u):rng();
            masks[0]=mode;masks[1]=diag;masks[6]=min2;
            ++arrays;
#ifdef __CUDACC__
            p.qBias=devMask;
            CHECK(cudaMemcpy(devMask,masks.data(),masks.size()*4,cudaMemcpyHostToDevice));
            probeMasks<<<(items.size()+255)/256,256>>>(p,tiles,in,int(items.size()),devOut);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(out.data(),devOut,items.size()*sizeof(Record),cudaMemcpyDeviceToHost));
#else
            p.qBias=masks.data();
            for(size_t z=0;z<items.size();++z)out[z]=readMask(p,tiles,items[z]);
#endif
            for(size_t z=0;z<items.size();++z){
                uint32_t want=oracle(masks,n,tiles,items[z]);
                const Record& a=out[z];
                if(a.before!=want || a.off!=want || a.on!=want){
                    fprintf(stderr,"word mismatch n=%d id=%zu mode=%d diag=%d trial=%d: %x, %x, %x vs %x\n",
                            n,z,mode,diag,trial,a.before,a.off,a.on,want);
                    return 3;
                }
            }
            cases+=items.size();
            if(n==800 && sms==132)special+=items.size();
        }
    }
#ifdef __CUDACC__
    CHECK(cudaFree(in)); CHECK(cudaFree(devMask)); CHECK(cudaFree(devOut));
#endif
    printf("PASS jobs=%llu scheduled=%llu padding=%llu arrays=%llu mask cases=%llu at800x132=%llu\n",
            jobs,scheduled,padded,arrays,cases,special);
    return 0;
}
"""
if __name__=="__main__":
    main()

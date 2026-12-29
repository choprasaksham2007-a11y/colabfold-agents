"""Check integer indexing on synthetic arrays using the two exact mask expressions."""
import argparse
from pathlib import Path
import subprocess
import os
from hashlib import sha256
import tempfile

def extract(repo, history):
    filename = 'af3/src/flash90.cuh'
    old = subprocess.check_output(['git','-C',str(history or repo),'show',
                             '52f2c2ede47b89fec5598a0c9b35d3c57df761a3:'+filename]).decode()
    new = (repo/filename).read_text(encoding='utf-8')
    assert sha256(old.encode()).hexdigest() == '0960ddcf502c100ac1509650f31a0dbbd8e66c6ea93c8b96b567999126a2d2af'
    assert sha256(new.encode()).hexdigest() == '44e4945cd22007133354d2645f2d3699df9a22b85bf5c4a58b061d5d50c83545'
    def getter(src):
        section=src[src.index(' streamRows8_4x4K(const __grid_constant__ Params p)'):]
        section=section[section.index('  auto getItemMask ='):].split('\n  };',1)[0]+'\n  };'
        assert section.count("base[0]")==1
        return section
    lines=old.splitlines()
    schedule='\n'.join(lines[680:696]+lines[741:762]).replace("FL90_DEVI","inline")
    assert schedule.count('inline bool')==2
    assert schedule.count('{') == schedule.count('}')
    split = old[old.index(' streamRows8_4x4K(const __grid_constant__ Params p)'):]
    start = split.index('    if constexpr (SPLIT) {\n      if (!split16Item(')
    mapping = split[start:].split('\n    uint32_t grp;',1)[0]
    assert 'return true;' in mapping and 'split16Item' in mapping
    return getter(old),getter(new),schedule,mapping

HEAD = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cassert>
#include <random>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ inline
#define CHECK(x) do { auto r=(x); if(r!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(r));exit(2);} } while(false)
#else
#define HD inline
#endif
#if !defined(__CUDA_ARCH__)
inline int count_bits(unsigned x) { return __builtin_popcount(x); }
#define __popc count_bits
#endif
constexpr int BQ=64;
struct Params {
  int rows, heads=4, items=0, tailP=0, tailE=0, tailHA=0, tailHB=0, tailTotS=0;
  uint32_t invH=0;
  const uint32_t* qBias=nullptr;
};
struct Item { int q, row, head; bool pair; };
inline uint32_t umulhi(uint32_t a, uint32_t b) {return (uint32_t)((uint64_t(a)*b)>>32);}
@@SCHED@@
bool at(Params p, bool qOrdK, int c, int k, int G, Item& out) {
    const int heads=p.heads, rg4=(p.rows+3)/4;
    constexpr bool SPLIT=true,SPARSE=true;
    int& q0=out.q; int& row0=out.row; int& h=out.head; bool& isPair=out.pair;
@@MAPPING@@
    return false;
}
'''
GET = r'''
template<bool AF3_FL8_SPLIT_MASK_OFFSET>
HD uint32_t @@NAME@@(Params p, Item v) {
    constexpr bool SPARSE=true, P8=false, P8T=false, SPLIT=true;
    constexpr int EXPF=224, LAST=48, tiles=16, qt1=16;
    const int heads=p.heads;
    auto isTri=[](bool,int){return false;};
    (void)EXPF; (void)SPLIT; (void)AF3_FL8_SPLIT_MASK_OFFSET;
@@GET@@
    return getItemMask(v.q,v.row,v.head,v.pair);
}
'''
TAIL=r'''
struct Triple { uint32_t old, off, on; };
HD Triple run(Params p, Item v) {
    return {baseline<false>(p,v), candidate<false>(p,v), candidate<true>(p,v)};
}
#ifdef __CUDACC__
__global__ void checkKernel(Params p, const Item* items, int n, Triple* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dst[i]=run(p,items[i]);
}
#endif
static uint32_t reference(const std::vector<uint32_t>& words,Item v) {
    int n=v.pair?3:4;
    uint32_t m=uint32_t(1)<<15;
    const int group=words[0]==2 ? v.row/4 : 0;
    for(int j=0; j<n; ++j) {
        const size_t index=16u+128u*group+32u*v.head+v.q/64+j;
        assert(index<words.size());
        m |= words[index];
    }
    if(words[1]&2){
        int d=v.row/64;
        for(int j=0; j<16; ++j)
            if(j==d || ((words[1]&8) && abs(j-d)==1)) m|=1u<<j;
    }
    m&=65535u;
    if(__builtin_popcount(m)<(words[6]?2:3))m|=words[6]?3u:7u;
    return m;
}
int main(int argc, char **argv) {
    if(argc!=2)return 1;
    std::mt19937 rng((unsigned)strtoul(argv[1],nullptr,10));
    uint64_t cases=0, packed=0, split=0, jobs=0, configs=0, rejected=0, target=0;
    size_t largest=0;
    const int capacity=8192;
    std::vector<Triple> got(capacity);
    std::vector<uint32_t> words(16+256*4*32);
#ifdef __CUDACC__
    Item *devItems; uint32_t *devWords; Triple *devResult;
    CHECK(cudaMalloc(&devItems,capacity*sizeof(Item)));
    CHECK(cudaMalloc(&devWords,words.size()*sizeof(uint32_t)));
    CHECK(cudaMalloc(&devResult,capacity*sizeof(Triple)));
#endif
    for(int rows=993; rows<=1008; ++rows) for(int sms:{114,120,128,132}) {
        Params p{rows}; p.items=4*4*((rows+3)/4);
        bool eligible = fillSplit16(p,sms,16);
        // KITE's same-LAST comparison at 132 SMs. Both split at 114.
        if(rows==1000 || rows==1008){
            if(sms==132)assert(eligible==(rows==1000));
            if(sms==114)assert(eligible);
        }
        if(!eligible){++rejected;continue;}
        for(bool order:{false,true}){
            std::vector<Item> items;
            std::vector<unsigned> coverage((rows+3)/4*4*16);
            for(int c=0;c<sms;++c) for(int k=0;k<=p.tailP+2;++k){
                Item v{};
                if(!at(p,order,c,k,sms,v))break;
                assert(0<=v.row && v.row<rows && v.row%4==0 && 0<=v.head && v.head<4);
                int q=v.q/64;
                assert(q>=0 && q+(v.pair?3:4)<=16 && v.q%64==0);
                unsigned offset=(v.row/4*4+v.head)*32+q;
                for(int j=0;j<(v.pair?3:4);++j){
                    ++coverage[(v.row/4*4+v.head)*16+q+j];
                    largest=std::max(largest,size_t(16+offset+j));
                }
                items.push_back(v);
                if(v.pair)++split;else ++packed;
            }
            assert(!items.empty() && items.size()<=capacity);
            assert(std::all_of(coverage.begin(),coverage.end(),[](auto a){return a==1;}));
            ++jobs;
#ifdef __CUDACC__
            CHECK(cudaMemcpy(devItems,items.data(),items.size()*sizeof(Item),cudaMemcpyHostToDevice));
#endif
            for(int mode:{1,2,9})for(int diag:{0,2,8,10})for(int flag:{0,1})for(int trial=0;trial<2;++trial){
                for(auto& m:words)m=trial==0 ? rng() : ((rng()&1u)?(1u<<(rng()%16)):0u);
                words[0]=mode;words[1]=diag;words[6]=flag;
                ++configs;
#ifdef __CUDACC__
                p.qBias=devWords;
                CHECK(cudaMemcpy(devWords,words.data(),words.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
                checkKernel<<<(items.size()+255)/256,256>>>(p,devItems,int(items.size()),devResult);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(got.data(),devResult,items.size()*sizeof(Triple),cudaMemcpyDeviceToHost));
#else
                p.qBias=words.data();
                for(size_t i=0;i<items.size();++i)got[i]=run(p,items[i]);
#endif
                for(size_t i=0;i<items.size();++i) {
                    const auto want=reference(words,items[i]);
                    if(got[i].old!=want || got[i].off!=want || got[i].on!=want){
                        fprintf(stderr,"Mismatch at %d %d %d %d %d %d %zu: %x %x %x vs %x\n",
                                rows,sms,int(order),mode,diag,trial,i,got[i].old,got[i].off,got[i].on,want);
                        return 3;
                    }
                }
                cases+=items.size();
                if(rows==1000 && sms==132)target+=items.size();
            }
        }
    }
#ifdef __CUDACC__
    CHECK(cudaFree(devItems));CHECK(cudaFree(devWords));CHECK(cudaFree(devResult));
#endif
    assert(target>0 && largest<words.size());
    printf("PASS schedules=%llu rejected=%llu quartets=%llu triples=%llu configs=%llu cases=%llu target=%llu max_index=%zu\n",
       (unsigned long long)jobs,(unsigned long long)rejected,(unsigned long long)packed,
       (unsigned long long)split,(unsigned long long)configs,(unsigned long long)cases,(unsigned long long)target,largest);
}
'''

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        cli.error("Python assertions must be enabled")
    cli.add_argument('repo',type=Path)
    cli.add_argument('--history',type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--cuda',action='store_true')
    mode.add_argument('--sanitize',action='store_true')
    cli.add_argument('--negative',action='store_true')
    cli.add_argument('--seed',type=int,default=919)
    args=cli.parse_args()
    before,after,sched,mapping=extract(args.repo,args.history)
    if args.negative:
        assert after.count('(offset + qt0)')==1
        after=after.replace('(offset + qt0)','(offset + qt0 + 1)')
    text=(HEAD.replace('@@SCHED@@',sched.replace('__umulhi(','umulhi(')).replace('@@MAPPING@@',mapping)+
          GET.replace('@@NAME@@','baseline').replace('@@GET@@',before)+
          GET.replace('@@NAME@@','candidate').replace('@@GET@@',after)+TAIL)
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/('fixture.cu' if args.cuda else 'fixture.cpp')
        exe=src.with_suffix('.exe' if os.name=='nt' else '.out')
        src.write_text(text)
        flags=['nvcc','-gencode','arch=compute_86,code=sm_86','-gencode','arch=compute_90a,code=sm_90a'] if args.cuda else ['g++','-Wall','-Wextra','-Werror']
        if args.sanitize:
            flags+=['-fno-omit-frame-pointer','-fsanitize=address,undefined','-fno-sanitize-recover=all','-D_GLIBCXX_ASSERTIONS']
        subprocess.run([*flags,'-std=c++17','-O2',str(src),'-o',str(exe)],check=True)
        env=os.environ.copy()
        env.pop('AF3_FL_SPLIT16',None)
        result=subprocess.run([str(exe),str(args.seed)],env=env,capture_output=True,text=True)
        if args.negative:
            if result.returncode!=3 or 'Mismatch' not in result.stderr:
                raise ValueError(result)
            print('PASS bad offset rejected')
        elif result.returncode:
            raise ValueError(result)
        else:
            print(result.stdout.strip())
if __name__=='__main__':
    main()

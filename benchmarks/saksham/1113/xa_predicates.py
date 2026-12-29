"""Exercise reviewed PR 1113 raw-overflow expressions one packed position at a time."""
from pathlib import Path
import argparse,os,subprocess,tempfile
from xa_inverse import pin, REV

def build(repo):
    pin(repo)
    lines=subprocess.check_output(['git','-C',str(repo),'show',
                                   REV+':af3/src/denoisegemm90.cuh']).decode().splitlines()
    def section(a,b):
        part='\n'.join(lines[a-1:b])
        return part.replace('#pragma unroll','').replace('__device__ __forceinline__','inline')
    return r'''
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
using std::uint32_t;
void atomicOr(unsigned *a,unsigned x){*a|=x;}
struct Params {int liveM,ntok,M; unsigned *pvOvf,*pvDiag;unsigned forceInf;};
struct Block {int x;};
''' + section(261,263) + r'''
void run(int kind, Params p, int g, int offset, int j, uint32_t val) {
    uint32_t accH[48]{};
    accH[j]=val;
    int r0=offset+g,r1=r0+8,tg=offset;
    uint32_t ovfBits=0u;
    Block blockIdx{0};
    int wg=0,wiw=0,lane=0,ub=0,sj=0;
''' + section(7792,7794) + r'''
    if(kind==2){
''' + section(7810,7817) + r'''
    }else if(kind==3){
''' + section(7951,7958) + r'''
    }else{
''' + section(7852,7859) + r'''
    }
''' + section(8018,8021) + r'''
}
int main(){
    constexpr uint32_t bits[]={0u,0x8000u,0x7bffu,0xfbffu,0x7c00u,0xfc00u,0x7e01u,0x7c01u,0xffffu};
    int count=0,hits=0;
    for(int k=0;k<4;++k) for(int valid=0;valid<=16;++valid) for(int g=0;g<8;++g) {
        for(int reg=0;reg<48;++reg) for(int high=0;high<2;++high) for(uint32_t val:bits) {
            unsigned any=0x40u,diag=0x05u;
            // Rows 640..655. Q/K/gate use flat limits and V uses a sample-local limit.
            Params p{k==2?3201:640+valid,k==2?640+valid:600,3216,&any,&diag,0};
            run(k,p,g,640,reg,high?val<<16:val);
            bool expect=(g+8*(reg%2)<valid)&&((val&0x7fffu)>0x7bffu);
            if(any!=(expect?0x41u:0x40u)||diag!=(expect?0x25u:0x05u))
                {std::cerr<<"raw diagnostic mismatch\n";return 2;}
            ++count;
            hits+=expect;
        }
    }
    for(int ptr=0;ptr<4;++ptr) for(unsigned f:{0u,0x10u,0x20u,0x21u}){
        unsigned any=0,diag=0;
        Params p{3073,3073,3088,(ptr&1)?&any:nullptr,(ptr&2)?&diag:nullptr,f};
        run(0,p,0,0,0,0u);
        bool yes=f&0x20u;
        if(any!=(yes&&(ptr&1)?1u:0u)||diag!=(yes&&(ptr&2)?0x20u:0u))
            throw std::runtime_error("force or optional pointer mismatch");
    }
    std::cout<<"PASS isolated packed probes="<<count<<" live nonfinite hits="<<hits
             <<" force/pointer cases=16\n";
}
'''

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('--negative',action='store_true')
    p=ap.parse_args()
    if not __debug__:ap.error('Enable assertions')
    src=build(p.repo)
    if p.negative:
        assert src.count('r1 < p.liveM')==2
        src=src.replace('r1 < p.liveM','r1 < p.M')
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'guards.cpp'
        path.write_text(src,encoding='utf8')
        out=path.with_suffix('.exe' if os.name=='nt' else '.out')
        subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror',str(path),'-o',str(out)],check=True)
        test=subprocess.run([str(out)],text=True,capture_output=True,cwd=folder)
        if p.negative:
            assert test.returncode!=0 and 'raw diagnostic mismatch' in test.stderr,test
            print('PASS negative: substituting M for liveM was detected')
        else:
            test.check_returncode()
            print(test.stdout.strip())

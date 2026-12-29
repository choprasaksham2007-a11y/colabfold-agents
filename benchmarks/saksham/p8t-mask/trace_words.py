"""Count the actual C++ mask subscripts at KITE's 796/797 boundary."""
from pathlib import Path
import argparse
import os
import re
import subprocess
import tempfile

from p8t_test import build


PROBE = r"""
static std::vector<unsigned> visits(16+256*4*32);
static const uint32_t* origin=nullptr;
static unsigned pairs=0, second=0, total=0;
static uint32_t track(const uint32_t* addr,bool extra,int row){
    const auto pos=addr-origin;
    assert(pos>=16 && size_t(pos)<visits.size());
    ++visits[size_t(pos)];
    ++total;
    if(extra && row==792){
        assert((pos-16)%32==8 || (pos-16)%32==9);
        ++second;
    }
    return *addr;
}
"""


MAIN = r"""
int main(){
    checkGate();
    std::vector<uint32_t> words(visits.size(),1u);
    words[0]=2;words[1]=0;words[6]=0;
    origin=words.data();
    for(int n=785;n<=800;++n) for(int sms:{114,132}) for(bool order:{false,true}){
        std::vector<unsigned> reference(visits.size(),0);
        int groups=(n+3)/4;
        for(int g=0;g<groups;++g)for(int head=0;head<4;++head)for(int q=0;q<13;++q)
            reference[16+128*g+32*head+q]=1;
        Params p{n};
        p.qBias=origin;
        schedule(p,13,sms);
        assert((p.tailHA!=0)==(n==800 && sms==132));
        const unsigned g8=(n+7)/8;
        const unsigned wantPad=4*3*(2*g8-groups);
        for(int variant:{0,1,2}){
            std::fill(visits.begin(),visits.end(),0u);
            unsigned items=0,padding=0;
            pairs=second=total=0;
            for(int c=0;c<sms;++c)for(int k=0;k<p.fullWaves+10;++k){
                Item v{};
                if(!get(p,13,sms,k,c,order,v))break;
                unsigned before=total;
                uint32_t value=variant==0?origRead<false>(p,13,v):
                               variant==1?propRead<false>(p,13,v):propRead<true>(p,13,v);
                if(v.row>=n){
                    ++padding;
                    assert(total==before && value==(4096u|7u));
                }
                if(v.pair && v.row==792)++pairs;
                ++items;
            }
            if(visits!=reference){
                fprintf(stderr,"payload mismatch n=%d sms=%d variant=%d\n",n,sms,variant);
                return 3;
            }
            assert(items==28*g8 && padding==wantPad);
            assert(total==unsigned(groups)*52);
            if(n==796 || n==797 || n==800){
                assert(items==2800 && pairs==4);
                assert(second==(n==796?0u:8u));
                assert(total==(n==796?10348u:10400u));
                if(variant==2 && order && sms==132)
                    printf("%d items=%u pad=%u row792_second=%u distinct=%u\n",n,items,padding,second,total);
            }
        }
    }
    printf("PASS 16 lengths x 2 grids x 2 orders x original/off/on\n");
}
"""


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo',type=Path)
    cli.add_argument('--history',type=Path)
    cli.add_argument('--negative',action='store_true',help="Remove the second-row guard in the candidate")
    args=cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    src=build(args.repo,args.history,None).split('struct Record {',1)[0]
    marker='template<bool P8T_MASK>'
    if src.count(marker)!=2:
        raise ValueError('Unexpected getter count')
    src=src.replace(marker,PROBE+'\n'+marker,1)
    if args.negative:
        start=src.index('HD uint32_t propRead')
        src=src[:start]+src[start:].replace('isRg4 && isPair && row0 + 4 < p.rows',
                                             'isRg4 && isPair && (P8T_MASK || row0 + 4 < p.rows)',1)
    def sub(m):
        extra='true' if m[1]=='base2' else 'false'
        return f'track({m[1]} + {m[2]}, {extra}, row0)'
    src,count=re.subn(r'\b(base2?)\[([0-3])\]',sub,src)
    if count!=15:
        raise ValueError(f'Unexpected subscript count {count}')
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'trace.cpp'
        exe=source.with_suffix('.exe' if os.name=='nt' else '.out')
        source.write_text(src+MAIN)
        subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror',
                        '-Wno-unknown-pragmas',str(source),'-o',str(exe)],check=True)
        res=subprocess.run([str(exe)],text=True,capture_output=True)
        if args.negative:
            if res.returncode!=3 or 'payload mismatch' not in res.stderr:
                raise ValueError(res)
            print('PASS rejected an omitted second-row guard')
        elif res.returncode:
            raise ValueError(res)
        else:
            print(res.stdout.strip())


if __name__=='__main__':
    main()

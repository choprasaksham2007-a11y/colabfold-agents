"""Check conditional C351/C352 index selection near 800. This cannot confirm device dispatch."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


C351 = "52f2c2ede47b89fec5598a0c9b35d3c57df761a3"
C352 = "bbae82ddd3cb243d25a8e5e9a9f534c695470055"
SOURCE = r"""
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <initializer_list>
namespace lfmath {
bool allowApprox(){return true;}
bool allowApprox2(){return true;}
}
@MAX@
// For n in 769..832 the short-circuit conditions qt1==13 and n>=769
// must be reached before any of these unused branches. Fail if invoked.
bool flS8_4x4_600(){std::abort();}
bool s8New4(int){std::abort();}
bool s8Q4(int){std::abort();}
int main(){
    constexpr int fl4x3Env=-1,fl4x3Env8=-1,s8RhEnv=-1,fl4x4Env8=-1;
    constexpr int BK=64,heads=4,pvHaccMode8=3,flP8_8=1;
    constexpr bool s8Low=false;
    int total=0, hits=0, special=0;
    for(int n=769;n<=832;++n) for(int sms: {114,132}) for(int flP8T_8: {0,1,2}){
        int qt1=(n+63)/64;
        struct {bool use4x3;} pl{};
        @490@
        auto pl8=pl;
        @13830@
        @13833@
        @13835@
        @13893@
        @13894@
        @13904@
        @13943@
        @13944@
        @13945@
        struct { int rows,heads,items; } ps{n,heads,0};
        const int LAST=lastW8,flP8T=flP8T_8;
        @11303@
        @11304@
        const bool run=(LAST<=32 && @PREDICATE@);
        @11308@
        @11309@
        assert(use4x4_8 && useRh8 && !isP8_8 && qt1==13);
        assert(old791==old791_8 && run==isP8T_8);
        assert(deal800==(n==800 && sms==132));
        const bool match=use4x4_8 && useRh8 && LAST==32 && run;
        const bool want=(flP8T_8==1 && n>=785 && n<=800) ||
                        (flP8T_8==2 && sms==132 && (n==792 || n==800));
        assert(match==want);
        if(flP8T_8==1 && sms==132 && (n==796 || n==797 || n==800)){
            assert(ps.items==2800);
            printf("%d items=%d LAST=%d RH=%d P8T=%d special=%d\n",n,ps.items,LAST,int(useRh8),int(run),int(deal800));
        }
        ++total;
        if(match)++hits;
        if(deal800 && match)++special;
    }
    assert(total==384 && hits==34 && special==2);
    printf("PASS cases=%d eligible=%d special=%d\n",total,hits,special);
}
"""


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history",type=Path)
    opts=cli.parse_args()
    if not __debug__:
        cli.error("Enable Python assertions")
    def read(commit,what):
        return subprocess.check_output(["git","-C",str(opts.history),"show",
                                        commit+":af3/src/"+what+".cuh"]).decode()
    before=read(C351,"flash90")
    original=set(x.strip() for x in before.splitlines())
    lines=read(C352,"flash90").splitlines()
    common=read(C352,"common")
    pos=common.index("inline int flFastMax(bool k8)")
    limit=common[pos:common.index("\n}",pos)+2]
    assert limit in read(C351,"common")
    src=SOURCE.replace("@MAX@",limit)
    for i in [490,11303,11304,11305,11308,11309,13830,13833,13835,13893,13894,13904,13943,13944,13945]:
        line=lines[i-1].strip()
        assert line in original
        if i==11305:
            assert line.startswith("if (flP8T &&") and " && approxExpAllowed()" in line
            src=src.replace("@PREDICATE@",line[4:].split(" && approxExpAllowed()")[0])
        else:
            src=src.replace(f"@{i}@",line)
    assert "@" not in src
    with TemporaryDirectory() as td:
        path=Path(td)/"check.cpp"
        path.write_text(src)
        target=Path(td)/("check.exe" if os.name=="nt" else "check")
        subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror",str(path),"-o",str(target)],check=True)
        env={k:v for k,v in os.environ.items() if not k.startswith("AF3_FL_FAST_MAX")}
        subprocess.run([str(target)],env=env,check=True)


if __name__=="__main__":
    main()

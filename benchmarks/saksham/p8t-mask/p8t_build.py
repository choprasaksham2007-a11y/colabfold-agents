"""Build independent option on the C351 13-tile mask path only."""
import argparse
from pathlib import Path
import sys
import csv
from hashlib import sha256
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hopper-bias'))
import build_check as bc
EXPECTED = 'eccb038040c7c0c7a30afab944a6d5ac1460ee1098bd58645ae174fa2113e8fa'
TARGETS = {(32,227,1,bt,0) for bt in (0,1)}


def inputs(repo, history):
    filename='af3/src/flash90.cuh'
    ref,sha,_=bc.REVISIONS["351"]
    old=subprocess.check_output(["git","-C",str(history or repo),"show",ref+":"+filename]).decode()
    src=(repo/filename).read_text(encoding='utf-8')
    dep=(repo/'af3/src/flash.cuh').read_text(encoding='utf-8')
    if sha256(old.encode()).hexdigest()!=sha or sha256(src.encode()).hexdigest()!=EXPECTED:
        raise ValueError("Source revision")
    trusted=subprocess.check_output(["git","-C",str(history or repo),"show",ref+":af3/src/flash.cuh"]).decode()
    if dep!=trusted:
        raise ValueError("Helper header")
    return old,src,dep.splitlines()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--history',type=Path)
    cli.add_argument('--family',choices=['target','primary','neighbors'],default='target')
    cli.add_argument('--flags',choices=['normal','lineinfo'],default='normal')
    cli.add_argument('--read-only',action='store_true')
    cli.add_argument('--cached',type=Path,help="Reuse the exact same C351 base inputs from split-offset")
    args=cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    old,src,dep=inputs(args.repo,args.history)
    args.output.mkdir(parents=True,exist_ok=True)
    expected={'target':2,'primary':16,'neighbors':42}[args.family]
    data={}
    for v in ('base','off','on'):
        tag=f"{args.family}-{args.flags}-{v}"
        body=bc.isolated(old if v=='base' else src,dep,'primary' if args.family=='primary' else 'neighbors')
        if args.family=='target':
            body=''.join(line for line in body.splitlines(keepends=True) if
                         not line.startswith("template __global__ void") or 'K<32,true,227,false,' in line)
        if v=='on':
            body='#define AF3_FL8_P8T_MASK 1\n'+body
        stem=args.output/tag
        if args.cached and v=='base' and args.family!='target':
            stem=args.cached/tag
        elif not args.read_only:
            print(tag,flush=True)
            bc.compile_source(body,stem,'base',args.flags)
        assert stem.with_suffix('.cu').read_text()==body
        data[v]=bc.parse(stem)
        assert len(data[v])==expected
    base,off,on=data.values()
    assert len(base)==expected and base.keys()==off.keys()==on.keys()
    changed={k for k in base if base[k]!=on[k]}
    for k in sorted(changed):
        print(k,base[k][:-1],'->',on[k][:-1],flush=True)
    assert base==off
    assert changed==(TARGETS if args.family!='primary' else set())
    for k in changed:
        a,b=base[k],on[k]
        assert a[1:4]==b[1:4]==(77,32,30)
        assert a[4:10]==((3,3,8,16,16,96),(2,2,8,12,12,96))[k[3]]
        assert b[4:10]==(0,0,0,0,0,96)
        assert a[0]>b[0] and a[4]==a[5]>0
    with (args.output/f'{args.family}-{args.flags}.csv').open('w',newline='') as fp:
        out=csv.writer(fp,lineterminator='\n')
        out.writerow('mode last expf rh bt split non_nop mma arrive depbar ldl stl stack stores loads reg hash'.split())
        for v,items in data.items():
            for k,vals in sorted(items.items()):
                out.writerow([v,*k,*vals])
    print('defaults:',base==off, 'changed:',len(changed),'controls:',expected-len(changed),flush=True)


if __name__=='__main__':
    main()

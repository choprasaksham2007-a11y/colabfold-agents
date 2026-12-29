"""Validate a later revision of the isolated kernel plus the three reviewed changes."""
from pathlib import Path
from itertools import permutations
from hashlib import sha256
import argparse
from tempfile import TemporaryDirectory
import subprocess
import re
from p8t_build import bc

file='af3/src/flash90.cuh'
revision='24c3d267c41151dc897171b71ce2a554ca4d80f7'
base='bcf565cc2da10b420e70bfb8bbfc4440dce28b36'
changes={
    'xor': 'd44082db2c8e78a70dfe28161b27c1a5c46e66c7',
    'split': '7586feb31e80f71c027496db07ea94a701182715',
    'mask': 'aaabf70cc995d5f14f4de1a068657b5ec619cfe1'
}
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])

def merged(repo):
    obj=git(repo,'rev-parse',revision+':'+file).decode().strip()
    assert obj=='d2b3b1296b160399bb6760f2ec61fd8b2d468388'
    old=git(repo,'show',base+':'+file)
    current=git(repo,'show',revision+':'+file)
    diff=git(repo,'diff','--unified=0',base,revision,'--',file)
    assert diff.count(b'@@ -')==5
    assert git(repo,'show',base+':af3/src/flash.cuh')==git(repo,'show',revision+':af3/src/flash.cuh')
    dep=git(repo,'show',revision+':af3/src/flash.cuh').decode().splitlines()
    reference={}
    results=set()
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'base').write_bytes(old)
        for name,commit in changes.items():
            (d/name).write_bytes(git(repo,'show',commit+':'+file))
        for seq in permutations(changes):
            buf=current
            for n,name in enumerate(seq):
                (d/'current').write_bytes(buf)
                buf=git(tmp,'merge-file','-p','current','base',name)
                if n==0:
                    tree=git(repo,'merge-tree','--write-tree',revision,changes[name]).decode().strip()
                    assert git(repo,'show',tree+':'+file)==buf
                    reference[name]=buf
            results.add(buf)
    combined,=results
    print('PASS six C352 orders and three per-PR trees', sha256(combined).hexdigest(),flush=True)
    return old.decode(),current.decode(),combined.decode(),dep

def isolated(src,dep,family):
    lines=src.splitlines()
    def section(start, end):
        return f'\n#line {start} "flash90.cuh"\n' + "\n".join(lines[start-1:end]) + "\n"
    prefix = bc.HEADER + "\n".join(dep[101:103]+dep[241:250]) + "\n"
    prefix += section(11,30)+section(59,70)+section(584,625)+section(742,1434)+"\n#endif\n"
    start=lines.index("#ifndef AF3_BS8")+1
    end=lines.index("}",start)+1
    body=section(start,end)
    assert 'streamRows8_4x4K(' in body
    selected=['K<32,true,227,false,','K<48,true,224,true,']
    if family=='all':
        selected+=['K<32,true,226,false,','K<32,false,226,false,','K<64,true,226,false,','K<64,false,226,false,']
    specs=[]
    for mode in ('neighbors','primary'):
        for line in bc.isolated(src,dep,mode).splitlines():
            if line.startswith('template __global__ void') and any(t in line for t in selected):
                if '226,false,' in line and 'true,true,true,2,true>' in line:continue
                specs.append(line)
    assert len(specs)==(8 if family=='all' else 4),specs
    return prefix+body+'\n'+'\n'.join(specs)+'\n}\n'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('ccroot',type=Path)
    ap.add_argument('--read-only',action='store_true')
    ap.add_argument('--check-tree',action='store_true')
    ap.add_argument('--flags',choices=['normal','lineinfo'],default='normal')
    args=ap.parse_args()
    if not __debug__:
        ap.error('Enable Python assertions')
    old,new,combined,dep=merged(args.repo)
    code=isolated(new,dep,'all')
    pristine=bc.isolated(old,dep,'primary')
    def norm(s):return re.sub(r'^#line [0-9]+','',s.split('template __global__ void')[0],flags=re.M)
    assert norm(code)==norm(pristine)
    out=args.ccroot/'verify352'
    merged_body=isolated(combined,dep,'all')
    if args.check_tree:
        print("Extracted kernel baseline matches C351 except line numbers")
        return
    out.mkdir(exist_ok=True)
    data={}
    for name,flags,body in [('base','',code),('default','',merged_body),
                            ('all','#define AF3_FL8_BIAS_XOR 1\n#define AF3_FL8_SPLIT_MASK_OFFSET 1\n#define AF3_FL8_P8T_MASK 1\n',merged_body)]:
        stem=out/(name+'-'+args.flags)
        text=flags+body
        if not args.read_only:
            print("Build",stem.name,flush=True)
            bc.compile_source(text,stem,'base',args.flags)
        assert text==stem.with_suffix('.cu').read_text()
        data[name]=bc.parse(stem)
    assert data['base']==data['default'] and len(data['base'])==8
    ref={}
    orig={}
    for family in ('primary','neighbors'):
        ref.update(bc.parse(args.ccroot/'p8t-opt-joint'/(family+'-all')))
        orig.update(bc.parse(args.ccroot/'split'/(family+'-normal-base')))
    for k,vals in sorted(data['all'].items()):
        assert orig[k]==data['base'][k] and vals==ref[k] and vals!=orig[k]
        print('PASS',k,'LDL STL',orig[k][4:6],vals[4:6],flush=True)
    print('PASS C352',args.flags,len(data['all']),flush=True)

if __name__=='__main__':main()

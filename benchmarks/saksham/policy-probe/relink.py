"""Tiny offline design probe. Compile only the pinned host decisions and a dummy kernel."""
import argparse,hashlib,itertools,os,re,shutil,struct,subprocess,sys,tempfile
from pathlib import Path
from functools import lru_cache
HOME=Path(__file__).resolve().parent
versions={
 352:('1ff64b5389b7e3d8b82aadc2d78988c68a1e2805','7ab7e4d140bd12c3c509b61d3a9f3ceca4901862','d2b3b1296b160399bb6760f2ec61fd8b2d468388'),
 353:('9ea3e7742013adbfb141a853ff24f239befb1c28','652738480eaf09cb523c7595411645672d20dd90','de8c945107f6d473a8c675f2dba5990d49f8506c'),
 354:('b63f370e50fd5fb3ce3db4d069709a2cdc58d021','a8a1c57ccfccb6ce2165643e1a1dd7a579f766f2','de8c945107f6d473a8c675f2dba5990d49f8506c')}
payload={352:'{0,0,3,3,0}\n',353:'{0,1,0,3,0}\n',354:'{1,1,0,3,0}\n',0:'{1,1,0,3,1}\n'}
common='26d9cd5fed4b73236f0433da2bd2b923766ee481'
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args])
def read(repo,v,fn,h):
    data=git(repo,'show',versions[v][0]+':af3/src/'+fn)
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==h
    return data.decode().splitlines()
def caller(repo,v=None):
    a=v or 354
    c=read(repo,a,'common.cuh',common)
    host=read(repo,a,'af3.cu',versions[a][1])
    f=read(repo,a,'flash90.cuh',versions[a][2])
    conf=read(repo,a,'confidence.cuh','708c7498a9cf371c6817de808b0500d5929544e4')
    parts=[c[477],f[72],f[73],f[88 if a==352 else 87]]
    assert 'spModeEnv' in parts[0] and 'spSoftEnv' in parts[-1]
    code=(HOME/'caller.cpp').read_text()
    code=code.replace('// SCOPE','\n'.join(conf[1277:1279])).replace('// MARK',conf[1293])
    if a==352:
        parts.extend(f[113:115]);policy=f[77];diag=f[11623]
    else:
        parts.extend(f[115:117]);policy='\n'.join(f[89:91]);diag='\n'.join(f[11625:11627])
    choice='\n'.join(host[1322:1328])
    parent='\n'.join(read(repo,a,'pairtrack.cuh','59c4f3de80998287b5853fece192b719e91228b3')[2459:2463])
    offset=2 if a==352 else 0
    helpers='\n'.join([c[482],f[74]]+f[164-offset:193-offset])
    selector=c[39:42]+[c[471],c[484],f[114-offset]]+f[130-offset:144-offset]
    reset=f[150-offset:161-offset]
    keep=f[11611-offset:11618-offset]
    assert 'spSelEnv()' in selector[6] and 'spFoldReset' in reset[0] and 'if (keep)' in keep[-2]
    assert 'spPassIdx = 0' in host[1297] and '++spPassIdx' in host[1411]
    code=(code.replace('// SELECTOR GLOBALS','\n'.join(selector))
          .replace('// SELECTOR RESET','\n'.join(reset)).replace('// SELECTOR BODY','\n'.join(keep))
          .replace('// FOLD RESET',host[995]).replace('// JOB INDEX',host[1297])
          .replace('// SELECTOR PASS','\n'.join(host[1328:1335])).replace('// NEXT PASS',host[1411]))
    assert parent.count('!fl90::CONF_LAST_BLOCK')==1 and 'spConfEnv()' in helpers
    if v==0:
        # A synthetic toggle, not a claim about any private or future release.
        parent=parent.replace('!fl90::CONF_LAST_BLOCK','true')
    if v is None:
        assert choice.count('(lastPass > 0 ? (lastPass + 1) : 0)')==1
        choice=choice.replace('(lastPass > 0 ? (lastPass + 1) : 0)',
            '''((fp8TriHopper() ? test_defaults_v1.full8 : test_defaults_v1.full16)
               ? (lastPass > 0 ? (lastPass + 1) : 0)
               : std::min(10, std::max(0, lastPass)))''')
        assert 'spSoftEnv()) ? 0 :' in policy and '? 3 : spDiagEnv()' in diag
        policy='#include "policy.h"\n'+policy.replace('spSoftEnv()) ? 0 :','spSoftEnv()) ? test_defaults_v1.softDiag :')
        diag=diag.replace('? 3 : spDiagEnv()','? test_defaults_v1.confDiag : spDiagEnv()')
        parent=parent.replace('!fl90::CONF_LAST_BLOCK','(test_defaults_v1.allowLast || !fl90::CONF_LAST_BLOCK)')
    return (code.replace('// GETTERS','\n'.join(parts)).replace('// POLICY',policy)
            .replace('// DIAGONAL',diag).replace('// CHOICE',choice)
            .replace('// PARENT GETTERS',helpers).replace('// PARENT',parent))
def cases(small):
    modes=[None,'1','2','9']
    soft=[None,'0','1']
    passes=[None,'','-1','0','1','10','11','98','99','100']
    diagonal=[None,'','0','3','7','-1']
    for m,s,p,d in itertools.product(modes,soft,passes,diagonal):
        if small and not ((m is None and s is None) or (p is None and d is None)):continue
        yield (m,s,p,d,None,None)
    for guard in ('0','1',''):
        yield (None,None,None,None,guard,None)
    for sel in ('0','1','2','4','0x08','0x20','0x3f'):
        yield (None,None,None,None,None,sel)
def num(value,default):return default if value is None else int(value or '0')
@lru_cache(maxsize=None)
def grid(v,m,p):
    vals=[]
    for bits in (16,8):
        for last in (*range(13),19,30,31,32):
            for variant in range(4):
                coarse=min(6,last+1) if variant==1 else 0
                # Compute the chosen set directly, including both kinds of non-mode-2 path.
                first=0
                if p is not None:
                    value=num(p,0)
                    high=last if value<0 else last+1 if value>98 else min(last,value)
                elif m==2:
                    inclusive=(v in (0,354) or (v==353 and bits==16))
                    high=(last+1 if last else 0) if inclusive else min(10,last)
                elif coarse>=3:
                    first,high=2,coarse
                else:high=max(0,min(8,last-2))
                mask=0 if variant>=2 else (1<<high)-(1<<first)
                vals.extend((high,mask))
    for block,ok in [(48,1),(51,1),(-1,0),(0,0),(2,1),(55,1),(56,0),(56,1),(63,1),(-1,0),(-1,0)]:
        for direction in (0,1):
            for setting in range(16):
                key=2*block+direction if block>=0 else -1
                admitted=ok and (setting==1 or (v==0 and setting==3))
                vals.extend((key,int(admitted)))
    return tuple(vals)
def warm_trace(v,mask):
    selected={i for i in range(32) if mask & (1<<i)}
    upper=3 if v in (352,353) else 4
    for mutation in range(4):
        for job in range(2):
            start=3 if job and mutation in (1,3) else 0
            seeded=bool(job and mutation in (2,3))
            yield from (start,seeded)
            for p in range(3):
                index=start+p
                scheduled=index in selected
                remaining=len(selected.intersection(range(index,start+upper))) if scheduled else 0
                effective=scheduled or (p==0 and not seeded)
                yield from (4,1,scheduled,remaining,effective)
def oracle(v,env):
    mode,soft,passes,diag,guard,sel=env
    m=num(mode,2)
    d=num(diag,0)
    expected=[]
    for key in [-1,0,95,96,97,102,103,104,111,112]:
        if diag is not None:y=d
        elif m!=2:y=7
        elif v==352 or 96<=key<=103 or not num(soft,1):y=3
        else:y=0
        expected.append(y)
    expected.extend(grid(v,m,passes))
    sel=3 if sel is None else int(sel,0)
    if m==2 and passes is None and sel:
        expected.extend(warm_trace(v,sel|1))
    for saved in (0,1):
        for _ in range(2):
            reusable=(v==0 or not saved)
            expected.extend((4,reusable,5,reusable))
            for k in range(4):
                last=(k==3 and bool(num(guard,1)))
                ok=(v==0 or not last)
                expected.extend((last,96+2*k,ok,97+2*k,ok))
        expected.append(saved)
    return struct.pack('<'+str(len(expected))+'q',*expected)
def run(repo,folder,cuda,small):
    def build(*args,fail=False):
        r=subprocess.run(list(args),cwd=folder,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if fail:
            assert r.returncode and 'test_defaults_v1' in r.stderr,(args,r.stderr)
        elif r.returncode:raise RuntimeError((args,r.stdout,r.stderr))
        return r.stdout
    env0={k:v for k,v in os.environ.items() if not k.startswith('AF3_')}
    names=['AF3_FL_SP_'+x for x in ('MODE','SOFT','PASSES','DIAG')]+['AF3_CONF_GUARD','AF3_FL_SP_SEL']
    cpp=['g++','-O2','-std=c++17','-fno-lto']
    cmd=['nvcc','-std=c++17','-arch=sm_90a','-O2'] if cuda else cpp
    if cuda:
        nv=Path(shutil.which('nvcc')).resolve()
        link=cmd+['-L'+str(nv.parents[1]/'lib')]
    else:link=cmd
    print('compiler',build('g++','--version').splitlines()[0],build('nvcc','--version').splitlines()[-2] if cuda else 'host only',flush=True)
    for name in ('values.cpp','policy.h'):shutil.copyfile(HOME/name,folder/name)
    fn='caller.cu' if cuda else 'caller.cpp'
    (folder/fn).write_text(caller(repo))
    # No values.inc exists when the prepared object is compiled.
    build(*cmd,'-DSEPARATE_VALUES','-MMD','-MF','prepared.d','-c',fn,'-o','prepared.o')
    assert 'values.inc' not in (folder/'prepared.d').read_text()
    assert 'U test_defaults_v1' in build('nm','-u','prepared.o')
    if cuda:
        asm=build('cuobjdump','--dump-sass','prepared.o')
        assert 'policy_independent_canary' in asm and 'test_defaults_v1' not in asm
    before=(folder/'prepared.o').read_bytes()
    build(*link,'prepared.o','-o','omitted',fail=True)
    binaries={}
    fatbins=set()
    for v in payload:
        ref='reference'+str(v)
        (folder/(ref+'.cpp')).write_text(caller(repo,v))
        build(*cpp,ref+'.cpp','-o',ref)
        values=payload[v]
        assert re.fullmatch(r'\{[01],[01],[03],3,[01]\}\n',values)
        (folder/'values.inc').write_text(values)
        build(*cmd,'-MMD','-MF','normal.d','-c',fn,'-o','normal.o')
        assert 'values.inc' in (folder/'normal.d').read_text()
        ordinary='ordinary'+str(v);relinked='relinked'+str(v)
        build(*link,'normal.o','-o',ordinary)
        build(*cpp,'-MMD','-MF','values.d','-c','values.cpp','-o','policy.o')
        assert 'values.inc' in (folder/'values.d').read_text()
        assert re.fullmatch(r'[0-9a-f]+ 0*14 R test_defaults_v1\n',build('nm','-g','-S','--defined-only','policy.o'))
        assert not build('nm','-u','policy.o').strip()
        assert '.nv_fatbin' not in build('readelf','-SW','policy.o')
        build(*link,'prepared.o','policy.o','-o',relinked)
        assert (folder/'prepared.o').read_bytes()==before
        if cuda:
            build('objcopy','--dump-section','.nv_fatbin='+relinked+'.image',relinked,relinked+'.copy')
            image=(folder/(relinked+'.image')).read_bytes()
            assert len(image)>1024
            fatbins.add(hashlib.sha256(image).hexdigest())
        binaries[v]=[folder/x for x in (ref,ordinary,relinked)]
    if cuda:
        assert len(fatbins)==1
        print('Same linked .nv_fatbin in all four split outputs',next(iter(fatbins)),flush=True)
    # Passing an object from another version of the record interface must fail at link time.
    build('objcopy','--redefine-sym','test_defaults_v1=test_defaults_v2','policy.o','future.o')
    build(*link,'prepared.o','future.o','-o','wrong-abi',fail=True)
    matrix=list(cases(small))
    for v in payload:
        digest=hashlib.sha256()
        for vec in matrix:
            expected=oracle(v,vec)
            env={**env0,**dict((k,x) for k,x in zip(names,vec) if x is not None)}
            for exe in binaries[v]:
                got=subprocess.check_output([str(exe)],env=env)
                if got!=expected:
                    i=next((i for i,(a,b) in enumerate(zip(expected,got)) if a!=b),len(got))
                    raise RuntimeError((v,vec,exe.name,i//8,len(got),len(expected)))
            digest.update(expected)
        print('C'+str(v) if v else 'synthetic',len(matrix),'environments, 3 executables, Python parity',digest.hexdigest(),flush=True)
    empty=(None,)*6
    assert oracle(352,empty)!=oracle(353,empty)!=oracle(354,empty)
    assert oracle(354,empty)!=oracle(354,(*empty[:4],'0',None))
    # Deliberately omit the destructor's restoration. The next job can now have
    # exactly the right keys but the wrong decisions. This is a test mutation.
    target='~LastScope() { fl90::CONF_LAST_BLOCK = was; }'
    original=caller(repo,354)
    assert original.count(target)==1
    (folder/'stale.cpp').write_text(original.replace(target,'~LastScope() {}'))
    build(*cpp,'stale.cpp','-o','stale')
    for guard in (None,'0'):
        env=dict(env0)
        if guard is not None:env['AF3_CONF_GUARD']=guard
        want=struct.unpack('<98q',oracle(354,(*empty[:4],guard,None))[-98*8:])
        stale=struct.unpack('<98q',subprocess.check_output([str(folder/'stale')],env=env)[-98*8:])
        diffs=[i for i,(w,s) in enumerate(zip(want,stale)) if w!=s]
        assert diffs==([25,27,48] if guard is None else [74,76,97])
        assert want[19:24]==stale[19:24] and want[24:28]==(4,1,5,1)
        if guard is None:assert stale[24:28]==(4,0,5,0)
    print('PASS stale-scope control, keys 4/5 preserved while eligibility changes',flush=True)
    print('PASS frozen caller, missing and wrong-ABI controls, explicit and absent overrides',flush=True)
if __name__=='__main__':
    assert __debug__ and sys.byteorder=='little'
    p=argparse.ArgumentParser()
    p.add_argument('repo',type=Path)
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--small',action='store_true')
    opt=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:run(opt.repo.resolve(),Path(tmp),opt.cuda,opt.small)

"""Check two independent vector copies and their scalar side effects on synthetic buffers.
Only the pinned copy block is extracted. There is no model or dataset dependency.
"""
from pathlib import Path
from hashlib import sha1,sha256
import os,re,subprocess,sys,tempfile
REF='b63f370e50fd5fb3ce3db4d069709a2cdc58d021'
SRC='af3/src/'
def read(repo,name,identity):
    raw=subprocess.check_output(['git','-C',str(repo),'show',REF+':'+SRC+name])
    assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==identity
    return raw.decode().splitlines()
def audit(repo):
    assert __debug__
    s=read(repo,'sampler.cuh','28ff22db11680eb7347b8cbb4454df9959fa798a')
    d=read(repo,'diffusion.cuh','02183425d00824d2a5e8fa7bcc107189e65f6391')
    st=read(repo,'structural.cuh','505ec8f079924dee1aa28bf8d8f0ca260b1f6462')
    def occur(lines,pattern,start,stop):
        return [i for i in range(start,stop+1) if re.search(pattern,lines[i-1])]
    assert occur(s,r'\bnS4\b',1337,1430)==[1338,1378,1385]
    assert occur(s,r'\bnP4\b',1337,1430)==[1338,1379,1386]
    assert occur(s,r'\bdcSingle\b',1,len(s))==[1245,1378,1385]
    locations=subprocess.check_output(['git','-C',str(repo),'grep','-n','-F','"dc.single"',REF,'--',SRC]).decode()
    actual={tuple(line.split(':')[1:3]) for line in locations.splitlines()}
    wanted={(SRC+name+'.cuh',str(n)) for name,indices in [
        ('sampler',[1245]),('diffusion',[448,7599,7929,8178]),('structural',[306])
    ] for n in indices}
    assert actual==wanted,actual^wanted
    assert 'cudaMemcpyAsync(single, refinedSingle' in st[306]
    assert 'proj, single, 1, n, Cs' in d[448]
    assert 'stepPreCopyK<<<' in d[8182] and 'cudaMemcpyAsync(dcSingle,' in d[8194]
    assert not occur(d,r'\bpreSingle\b|"dc\.single"',7379,7412)
    assert occur(d,r'\bcond\b',4493,5746)==[4493,4524]
    assert occur(d,r'\bcond\.single\b',7924,8148)==[7932,7954,7983,8040,8046,8073,8074]
    assert occur(d,r'\bcond\b',7924,8148)==[7928,7929,7930,7932,7933,7954,7983,8040,8046,8073,8074]
    for i,word in {1159:'GRAPHS && !STAGES',1164:'loopSteps = steps - 1',1243:'dfOpt->usePre',1337:'captureBody =',1338:'mx4 = std::max(nS4, nP4)',1341:'mx4 + 255',1362:'DT_PRE_ON = dfOpt->usePre && dfOpt->preG;',1363:'TOMA_ACTIVE = tomaActive && tomaReady',1367:'cudaStreamBeginCaptureToGraph',1375:'pdlLaunch(augmentAndPreCopyStepK',1382:'augmentAndPreCopyStepK<<<',1395:'denoiseCore(*dfOpt'}.items():
        assert word in s[i-1],(i,s[i-1])
    for i,word in {4509:'&& splitTokens()',4514:'preG = DT_PRE_ON && DT_PRE_GN && !tok',4521:'&& !preG)',6366:'inline void dtap(',6371:'capturing != cudaStreamCaptureStatusNone) return',7610:'!splitTokens() && sh::DLO < 0',7929:'if (f.usePre)',7952:'if (!f.usePre)',7973:'tomaRun = TOMA_ACTIVE &&',8021:'if (tomaRun)',8043:'if (!usePackedPre)',8073:'if (DIFF_HALF)'}.items():
        assert word in d[i-1],(i,d[i-1])
    return '\n'.join(s[615:636])+'\n'
# Only the two independent copy clauses, index and scalar stores are shared.
# The argument list and callers are simple buffer probes.
def function(block,gpu=False):
    pre='extern "C" __global__ ' if gpu else ''
    coord='' if gpu else 'Index blockIdx, Index blockDim, Index threadIdx,'
    return pre+r'''void copyTest('''+coord+r'''
        const int *steps, int idx, unsigned augBlocks,
        float *dstNoise, const float *srcLevels,
        float4 *dstSingle, const float4 *preSingleBase, size_t nSingle4,
        float4 *dstSnProj, const float4 *preSnProjBase, size_t nSnProj4,
        unsigned long long stepOffN, unsigned long long stepOffR, int preSlot,
        size_t dtBaseRow, int dtBaseStep, int dtRowStride, unsigned long long* LF_DT_OFF) {
  const int s=steps[idx];
'''+block+r'''
}
'''
def run(repo,sanitize):
    src=audit(repo)
    folder=Path(__file__).resolve().parent
    body=(folder/'copy_cpu.cpp').read_text().replace('// FUNCTION',function(src))
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'probe.cpp'
        f.write_text(body)
        out=f.with_suffix('.exe' if os.name=='nt' else '.bin')
        flags=['-O2'] if not sanitize else ['-O1','-g','-fno-omit-frame-pointer','-fsanitize=address,undefined','-fno-sanitize-recover=all']
        subprocess.run(['g++',*flags,'-std=c++17','-pedantic','-Wall','-Werror','-Wextra',str(f),'-o',str(out)],check=True)
        subprocess.run([str(out)],check=True)
        print('copy block',sha256(src.encode()).hexdigest())
if __name__=='__main__':
    if '--emit' in sys.argv:
        print(function(audit(Path(sys.argv[1])),True))
    else:
        run(Path(sys.argv[1]),'--sanitize' in sys.argv)

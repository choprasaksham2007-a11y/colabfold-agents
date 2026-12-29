"""Emit only a pinned scheduler and two movement fragments for an isolated CUDA test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step-copy'))
from copy_audit import audit,read
repo=Path(sys.argv[1])
block=audit(repo)
s=read(repo,'sampler.cuh','28ff22db11680eb7347b8cbb4454df9959fa798a')
d=read(repo,'diffusion.cuh','02183425d00824d2a5e8fa7bcc107189e65f6391')
def lines(src,a,b):return '\n'.join(src[a-1:b])
for ln,t in [(360,'BRIDGE ? dStepIdx[2] : *dStepIdx'),(473,'dStepIdx[0] = next'),(506,'*dStepIdx = next'),(1251,'initState[0] = 1'),(1372,'bodyStep : -1'),(1373,'preSlot == 0'),(1673,'buildLoop(1 + headSteps, 1)'),(1674,'buildLoop(steps, unroll)')]:
    assert t in s[ln-1]
assert 'void preGWinCopyK(' in d[7347] and d[7377]=='}'
assert 'dStepIdx[2] = s;' in s[613]
print(lines(d,7348,7378))
print('inline std::pair<int,int> plan(int steps, int unrollAsked=4) {')
print(lines(s,1164,1165))
print(lines(s,1336,1336))
print('  return {headSteps,unroll};\n}')
print('''__global__ void moveSlices(int* dStepIdx, const float4* partial, unsigned augBlocks,
     float* dstNoise,const float* srcLevels, float4* dstSingle,const float4* preSingleBase,size_t nSingle4,
     float4* dstSnProj,const float4* preSnProjBase,size_t nSnProj4,unsigned long long* LF_DT_OFF,
     unsigned long long stepOffN,unsigned long long stepOffR, int preSlot,
     size_t dtBaseRow=0,int dtBaseStep=0,int dtRowStride=0) {''')
print(lines(s,613,614))
print(block+'}')

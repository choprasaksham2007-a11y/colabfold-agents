"""Extract pinned reductions and mask decisions. Synthetic, identical rows, no WGMMA."""
import hashlib
from pathlib import Path
import subprocess
import sys

REF = 'e4ea7751216cdd90effa41807f5f910d4ac68911'
REPO = Path(sys.argv[1])
HOME = Path(__file__).resolve().parent


def read(file, digest):
    content = subprocess.check_output(['git', '-C', str(REPO), 'show', REF+':af3/src/'+file])
    blob = b'blob '+str(len(content)).encode()+b'\0'+content
    if hashlib.sha1(blob).hexdigest() != digest:
        raise ValueError(file)
    return content.decode().splitlines()


def take(src, start, end):
    return '\n'.join(src[start-1:end])


f = read('fp8pair.cu', '71032a2ecbb61b1e0818d243f27a64e641e1422e')
s = read('flash90.cuh', '088bf77c501200b6c0e9d1e8e350dcebbcc4076d')
assert __debug__ and 'mx0 > -5000.f' in f[479] and 'mx > -1e29f' in s[2195]
assert 't < -10000.f' in f[227] and 'kMaskLo = 0xf753u' in f[424]
code = (HOME/'shift.cu').read_text()
for label, file, start, end in [
    ('HELPERS',f,135,177), ('RESTORE',f,421,444), ('NEW_LSE',f,446,482),
    ('NEW_WEIGHT',f,491,503), ('NEW_MASK',f,518,540),
    ('WARP',s,2081,2090), ('ORIG_LSE',s,2185,2196),
    ('ORIG_WEIGHT',s,2202,2212), ('ORIG_MASK',s,2233,2252)]:
    assert code.count('// '+label) == 1
    code = code.replace('// '+label, take(file,start,end))
assert code.count('kMaskLo = 0xf753u;') == 1 and code.count('> -5000.f') == 2
# Third arm only. Restore negative infinity itself. Finiteness already gates the LSE.
code = code.replace('kMaskLo = 0xf753u;', 'kMaskLo = fix ? 0xfc00u : 0xf753u;')
code = code.replace('mx0 > -5000.f', '(fix || mx0 > -5000.f)')
code = code.replace('mx1 > -5000.f', '(fix || mx1 > -5000.f)')
print(code)

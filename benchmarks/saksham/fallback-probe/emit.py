"""Two archived memory-reader routines with generated inputs and no application dependencies."""
import hashlib
from pathlib import Path
import subprocess
import sys

rev='0ecefc84fb46c8208424f62116b00ead3a022cf6'
src=Path(__file__).parent
blob=subprocess.check_output(['git','--no-replace-objects','-C',sys.argv[1],'cat-file','blob',
                              rev+':af3/src/atom.cuh'])
if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!='a1b2bfb74212f78f4d8279f301e204f03f4c15a6':
    raise ValueError("unexpected source")
a=blob.decode().splitlines()
shared=(src.parent/'slice-reader'/'gather.cu').read_bytes().replace(b'\r\n',b'\n')
if hashlib.sha1(b'blob '+str(len(shared)).encode()+b'\0'+shared).hexdigest()!='faf81e50dc287e6cf9900f1e2318e9bac887fd51':
    raise ValueError("use the matching slice-reader fixture")
s=shared.decode()
code=s.split('// KERNELS')[0]
code+='\n'.join(a[2903:2984])+'\n'
code+=s[s.index('template<typename T> struct Buffer'):s.index('struct Result')]
code+=(src/'fallback.cu').read_text()
for tag,i in [('// OUTER',3425),('// INNER',3482),('// FP32',3513)]:
    line=a[i-1].strip()
    if code.count(tag)!=1 or not line.startswith(('const bool useAggr16 = ','if (')):
        raise ValueError(tag)
    code=code.replace(tag,line)
print(code)

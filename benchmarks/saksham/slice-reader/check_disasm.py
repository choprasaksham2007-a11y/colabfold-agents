"""Cross-check the cuobjdump inventory with native SM90a code decoded by nvdisasm."""
from collections import Counter
import csv
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if not __debug__:
    raise RuntimeError("Assertions required")
base = Path(sys.argv[1]).resolve()
with TemporaryDirectory() as tmp:
    subprocess.run(['cuobjdump','-xelf','all',str(base/'h.o')],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
    image, = Path(tmp).glob('*.sm_90a.cubin')
    text = subprocess.check_output(['nvdisasm','-c','-ndf',str(image)], text=True)
    kernels = {}
    current = None
    for line in text.splitlines():
        if line.startswith('.text.') and line.endswith(':'):
            current = line[6:-1]
            if 'aggregateGather' not in current:
                current = None
            else:
                kernels[current] = []
            continue
        token = re.match(r'\s*/\*(\w+)\*/\s+(.*)$',line)
        if not token or not current:
            continue
        assert int(token[1],16)==16*len(kernels[current])
        first=token[2].split()
        if first[0].startswith('@'):
            first=first[1:]
        kernels[current].append(first[0].rstrip(';'))
assert len(kernels)==18
with (base/'static.csv').open(newline='') as file:
    rows = list(csv.DictReader(file))
    assert len(rows)==len(kernels)
    for name, ops in kernels.items():
        part = subprocess.check_output(['c++filt',name],text=True)
        arm = part.split('::',1)[0].split()[-1]
        params = part.split('<',1)[1].split('>',1)[0].split(', ')
        kind = ('e4m3' if params[0]=='true' else 'half') if len(params)==2 else 'plain'
        fp16 = int(params[-1]=='true')
        row, = [r for r in rows if (r['kind'],int(r['fp16']),r['arm'])==(kind,fp16,arm)]
        assert len(ops)-ops.count('NOP')==int(row['non_nop'])
        assert ops.index('ACQBULK')<ops.index('PREEXIT')
        early=Counter(ops[:ops.index('ACQBULK')])
        assert sum(count for op,count in early.items() if op.startswith('LDG.'))==int(row['pre_wait_ldg'])
        assert early['LDG.E.128.CONSTANT']==2
        assert early['LDG.E.64.CONSTANT']==(arm=='addrbuf')
        assert early['LDG.E.CONSTANT']==3+(arm=='indexbuf')
        assert all(not op.startswith(('STL','LDL')) for op in ops)
        rows.remove(row)
    assert not rows
print('nvdisasm verified 18 kernels and their pre-wait instructions')

"""Audit both 90a consumers in cuobjdump and compare ptxas resource reports."""
import csv
import re
import subprocess
import sys
from pathlib import Path

if not __debug__:
    raise ValueError('Run without -O')
out = Path(sys.argv[1])
actual = subprocess.check_output(['cuobjdump','-sass',str(out/'h.o')], text=True)
info = subprocess.check_output(['cuobjdump','--dump-resource-usage',str(out/'h.o')],text=True)
ptx = (out/'compile90.log').read_text()
names = re.compile(r'_ZN\d+(indexbuf|copybuf|addrbuf)\d+aggregateGather(Ln)?HK8ILb([01])E(?:Lb([01])E)?')
rows = {}
for fn in re.split(r'Function\s*:\s*',actual)[1:]:
    name = fn.split()[0]
    if not (match:=names.match(name)):
        continue
    arm, norm, one, two = match.groups()
    kind = 'plain' if not norm else ('e4m3' if one=='1' else 'half')
    f16 = int(two if norm else one)
    k = kind, f16, arm
    assert k not in rows
    regs, stack, shared, loc = map(int,re.search(
        r'Function\s+'+re.escape(name)+r':\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', info).groups())
    frame, stores, loads, count = map(int,re.search(
        r'properties for '+re.escape(name)+r'\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers',ptx).groups())
    assert (regs,stack,loc)==(count,frame,0)
    assert frame==stores==loads==0
    ops = re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]+)\s+',fn)
    assert len(ops)>50 and ops.count('ACQBULK')==ops.count('PREEXIT')==1
    cut = ops.index('ACQBULK')
    assert cut < ops.index('PREEXIT')
    pre = [op for op in ops[:cut] if op.startswith('LDG.')]
    assert len(pre)==(5 if arm=='copybuf' else 6), (k,pre)
    assert sum('.128' in op for op in pre)==2
    assert sum('.64' in op for op in pre)==int(arm=='addrbuf')
    assert not any(op.startswith(('STL','LDL')) for op in ops)
    rows[k] = regs,shared,len(pre),sum(op!='NOP' for op in ops)
assert len(rows)==18
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['kind','fp16','arm','registers','shared_with_reserved','pre_wait_ldg','non_nop'])
for k,v in sorted(rows.items()):
    assert v[:2]==rows[k[:2]+('copybuf',)][:2]
    writer.writerow((*k,*v))

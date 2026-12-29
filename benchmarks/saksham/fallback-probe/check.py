"""Verify all modes and first-word bit patterns independently from the CUDA fixture."""
import csv
from pathlib import Path
import struct
import sys
from collections import Counter
import itertools
if not __debug__:raise ValueError('Enable assertions')

cases={'off':(0,0,1,768,8,5),'partial':(0,1,1,768,8,1),
       'dense33':(2,1,1,768,33,5),'stepoff':(2,1,0,768,8,5),
       'width764':(2,1,1,764,8,5),'scalar':(1,1,1,767,8,5),'wide':(1,1,1,4100,8,1)}
todo=set(itertools.product(cases,range(4),range(1,17)))
total=Counter()
with Path(sys.argv[1]).open(newline='') as f:
    rows=csv.reader(f,strict=True)
    assert next(rows)=='case kind aggr16 step width dense batch mode level words current nan observed first_bits'.split()
    for row in rows:
        name=row[0]
        kind,aggr,step,width,dense,batch,mode,s,words,same,bad,checked=map(int,row[1:-1])
        assert (kind,aggr,step,width,dense,batch)==cases[name]
        todo.remove((name,mode,s))
        assert checked==words==batch*5*width
        assert (same,bad)==(words*(mode==0),words*(mode==1))
        bits=int(row[-1],16)
        if mode==1:
            assert (bits&0x7fffffff)>0x7f800000
        else:
            src={0:s,2:0,3:(s-1)&3}[mode]
            assert bits==struct.unpack('<I',struct.pack('<f',(src-14)/256))[0]
        total[mode]+=words
assert not todo and len(set(total.values()))==1
print('7 synthetic cases x 16 replays x 4 controls,',total[0],'FP32 outputs per control')
print('staged current 112/112, missed on poison 112/112, old finite 112/112, slot 112/112')
print('AGGR16 off at width 768 and batch 5:',16*5*5*768,'FP32 outputs per control')

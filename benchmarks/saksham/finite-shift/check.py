"""Integer oracle for the identical-row sweep. No GPU or floating-point reductions required."""
import collections
import csv
import hashlib
import itertools
import struct
import sys
from pathlib import Path

LOWS=(0,-4,-4992,-4996,-5000,-5004,-6144,-8192)
FULL=65535


def expected(lo,strong,layout,thr,cut):
    counts=[]
    for tile in range(16):
        support=(64,64*(tile!=strong),64*(tile==strong),0,32,1,1,64*(tile%2==0),48)[layout]
        score=lo+4*(tile==strong)
        assert struct.unpack('<e',struct.pack('<e',score))[0]==score
        counts.append(0 if cut and score<=-5000 else support*(16 if tile==strong else 1))
    total=sum(counts)
    live=sum(1<<t for t,c in enumerate(counts) if c)
    if total==0:
        return FULL,1,0
    # Equal scores are ordered by ascending bit position.
    chosen=mass=0
    for t in sorted(range(16),key=lambda i:-counts[i]):
        if chosen.bit_count()>=3 and 10*mass>=7*total and 1600*counts[t]<thr*total:
            break
        chosen|=1<<t
        mass+=counts[t]
    return chosen,0,live


def main(path):
    remaining=set(itertools.product(LOWS,range(16),range(9),(40,50)))
    masks,flags,supports=collections.Counter(),collections.Counter(),collections.Counter()
    records=0
    with path.open(newline='') as fp:
        rows=csv.reader(fp)
        assert next(rows)==('lower,strong,layout,threshold,stock,bad0,live0,fused,bad1,live1,control,bad2,live2').split(',')
        for row in rows:
            values=tuple(map(int,row))
            config=values[:4]
            remaining.remove(config)
            lo,strong,layout,thr=config
            good=expected(*config,False)
            new=expected(*config,True)
            assert values[4:]==good+new+good,(values,good,new)
            masks[lo]+=int(good[0]!=new[0])
            flags[lo]+=int(good[1]!=new[1])
            supports[lo]+=int(good[2]!=new[2])
            records+=1
            if layout==0 and strong==0 and thr==50 and -5004<=lo<=-4996:
                print(lo,*(f'{mask:#06x} bad={bad} live={live:#06x}' for mask,bad,live in (good,new,good)))
    assert not remaining and records==2304
    print('offset / current mask differences / flag differences / live bitmap differences')
    for low in LOWS:
        print(low,masks[low],flags[low],supports[low])
    print('rows',records,'current mask differences',sum(masks.values()),'control differences',0)
    print('CSV SHA256',hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))

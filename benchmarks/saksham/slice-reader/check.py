"""Validate exact reference hashes for small direct stores and check every control."""
import csv
import itertools
import struct
import sys
from pathlib import Path
from functools import lru_cache

if not __debug__:
    raise RuntimeError("Run with assertions")


@lru_cache(None)
def digest(n, batch, half, step):
    full = bytearray()
    narrow = bytearray()
    for sample in range(batch):
        for row in range(n):
            count = 2**(row % 4) if row % 6 else 0
            ids = [sample*8*n + (8*n-1) - row*8-j for j in range(count) if (8*row+j)%7]
            for col in range(768):
                total = sum(max(((j*768+col)*73+19)%63-31, 0) for j in ids)
                num = (row*7+col*13)%31-15 + (-1)**col * (step+1)
                value = (total / (count or 1) * 2 + num) / 256
                full.extend(struct.pack('<f',value))
                if half:
                    narrow.extend(struct.pack('<e',value/64))
                else:
                    bits = struct.unpack('<I',struct.pack('<f',value))[0]
                    rounded = (bits + 32767 + ((bits>>16)&1))>>16
                    narrow.extend(struct.pack('<H',rounded))
    result = 0xcbf29ce484222325
    for byte in full+narrow+bytearray([0xa5])*len(narrow):
        result = ((result ^ byte)*0x100000001b3) & 0xffffffffffffffff
    return f'{result:016x}'


def check(path):
    rows = [(1,1,8),(9,5,8),(33,1,16),(65,5,16)]
    levels = [0,1,4,9,16,92,95,159,160,199,200]
    todo = {(n,s,d,k,h,b,o,t) for n,s,d in rows for k in range(3)
            for h,b,t in itertools.product((0,1),(0,1),levels) for o in range(1+(k>0))}
    snapshot = stale = wide = short = nref = 0
    by_mode = {}
    with path.open(newline='') as f:
        records = csv.reader(f)
        assert next(records)=='rows batch dense kind fp16 bridge skip32 level slot missing_snapshot old_reader digest'.split()
        for rec in records:
            n,s,d,k,h,b,o,t,pos,q,old=map(int,rec[:-1])
            todo.remove((n,s,d,k,h,b,o,t))
            assert pos==((t+2)//3)%4 and q==(b==0 and t>0) and old==1
            snapshot+=q
            stale+=old
            short+=s*n*768
            wide+=s*n*768*(not o)
            key=n,s,d,k,h,o,t
            assert by_mode.setdefault(key,rec[-1])==rec[-1]
            if k==0 and n<=9:
                assert rec[-1]==digest(n,s,h,t)
                nref+=1
    assert not todo and len(by_mode)==440
    assert len(set(by_mode.values()))==440
    assert (snapshot,stale,nref)==(400,880,88)
    print('880 reference cases, two direct arms and a retained-copy control per case')
    print('checked elements per arm:',wide,'FP32 and',short,'16-bit')
    print('missing snapshot failures',snapshot,'stale reader failures',stale)
    print('independent whole-buffer digest checks',nref,'covering',digest.cache_info().currsize,'distinct plain outputs')


if __name__=='__main__':
    check(Path(sys.argv[1]))

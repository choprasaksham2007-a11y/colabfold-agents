"""Reconcile xa_forward logs with closed forms per output plane."""
import sys,re,csv
from pathlib import Path
from collections import Counter
from itertools import product
def roundup(n,k):return n+(-n)%k
def verify(p):
    lines=p.read_text().splitlines()
    assert lines[0]=='Packed halves verified 524288'
    end=lines[-1]
    assert end.startswith('PASS ')
    observed={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',end)}
    rows=list(csv.DictReader(lines[1:-1]))
    if len(rows)==64:
        expected={(n,5,132) for n in range(577,641)}
    else:
        expected=set(product((600,627,639,640,641,653,656,672,688,704,800,1000,1200,1400),(5,),(114,132)))
        expected|=set(product((3071,3072,3073),(1,),(132,)))
    sums=Counter()
    for line in rows:
        n,s,m=map(int,[line['n'],line['samples'],line['sms']])
        expected.remove((n,s,m))
        r=n*s; a=roundup(r,16)
        vRows=roundup(n,64)*s
        qRows=roundup(r,64)
        vu=qRows if n%16==0 else vRows
        first=max(i for i in range(1,m+1) if i*16<=m and (i-1)*3<qRows//64)
        other=max(i for i in range(1,m+1) if 12*first+4*i<=m and (i-1)*3<vu//64)
        assert list(map(int,line.values()))==[n,s,m,r,a,qRows//64,vu//64,first,other,r*4*16*48]
        sums.update(dict(cases=1,live=3072*r,checked_pairs=1536*r,
                         excluded_pairs_in_active_warps=(qRows-r)*1152+(-n%16)*s*384,
                         cross_sample_lane_rows=(-n%16)*(s-1)*4*4,
                         QK_zero=a*16*16*2,V_zero=(-n%32)*s*768,V_untouched=(vRows-s*roundup(n,32))*768))
    assert not expected and sums==observed,(expected,sums,observed)
    print(p.name,'matches',dict(sums))
if __name__=='__main__':
    assert __debug__
    for x in sys.argv[1:]:verify(Path(x))

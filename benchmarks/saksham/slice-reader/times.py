"""Read event timings. Report paired median percentage change and full range."""
from collections import defaultdict
import csv
import itertools
from pathlib import Path
from statistics import median
import sys

if not __debug__:
    raise ValueError('Assertions required')
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
data = defaultdict(list)
def delta(x,y):
    return 100*(y/x-1)


def read(path):
    expected = set(itertools.product((12,13),(200,400),range(3),range(2),range(12),range(8)))
    with path.open(newline='') as f:
        groups=defaultdict(dict)
        rows=csv.reader(f)
        assert next(rows)==['nvcc','rows','kind','cycle','block','slot','mode','level','us_per_step']
        for row in rows:
            v,n,k,r,b,s,arm,level=map(int,row[:-1])
            expected.remove((v,n,k,r,b,s))
            assert arm==([0,1,3,2,2,3,1,0][s]+b+r)%4 and level==(12+29*b+17*r)%200
            us=float(row[-1])
            assert 0<us<1e6
            groups[v,n,k,r,b][s]=(arm,us)
    assert not expected and len(groups)==288
    for (v,n,k,r,b),group in sorted(groups.items()):
        a=[]
        for arm in range(4):
            times=[us for which,us in group.values() if arm==which]
            assert len(times)==2
            a.append(sum(times)/2)
        data[v,n,k].append(a)


def report():
    print('NVCC rows reader A_us B_us C_us D_us contrast median_pct min_pct max_pct wins/24 first_pct second_pct')
    for (v,n,k),samples in sorted(data.items()):
        center=' '.join(f'{median(x):.3f}' for x in zip(*samples))
        for i,j in [(0,1),(0,2),(0,3),(3,1)]:
            d=[delta(x[i],x[j]) for x in samples]
            print(v,n,('plain','half','e4m3')[k],center,'ABCD'[j]+'/'+'ABCD'[i],
                  f'{median(d):+.3f} {min(d):+.3f} {max(d):+.3f}', sum(x<0 for x in d),
                  f'{median(d[:12]):+.3f} {median(d[12:]):+.3f}')


if __name__=='__main__':
    read(root/'times.csv')
    report()

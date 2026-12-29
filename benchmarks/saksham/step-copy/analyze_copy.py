"""Verifies experimental balance and produces a compact per-size local table."""
from collections import Counter,defaultdict
from itertools import permutations
from math import isfinite,sqrt
from statistics import median
from pathlib import Path
import csv,sys
def read(path,seed):
    groups=defaultdict(list)
    with path.open(newline='') as inp:
        for row in csv.DictReader(inp):
            n=int(row['n'])
            assert int(row['seed'])==seed and int(row['nodes'])==16
            assert int(row['a'])*4==n*384 and int(row['b'])*4==n*768
            groups[n].append(row)
    assert set(groups)==set(range(200,1401,200))
    for n,rows in sorted(groups.items()):
        assert [int(x['rep']) for x in rows]==list(range(24))
        assert Counter(x['order'] for x in rows)=={''.join(p):4 for p in permutations('ABC')}
        base,delta,eff,control,wins=[],[],[],[],0
        for x in rows:
            a,b,c=(float(x[v+'_us']) for v in ('baseline','omit','control'))
            assert all(isfinite(y) and y>0 for y in (a,b,c))
            ref=sqrt(a*c)
            base.append(ref)
            delta.append(ref-b)
            eff.append(100*(1-b/ref))
            control.append(100*(1-c/a))
            wins+=int(b<ref)
        yield seed,n,199*n*384*8,wins,*[f'{median(v):.6f}' for v in (base,delta,eff,control)]
def main(folder,seeds):
    assert __debug__
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('seed n avoided_bytes_199 wins baseline_us saved_us pct control_pct'.split())
    for seed in seeds:out.writerows(read(folder/('pair-copy-'+str(seed)+'.csv'),seed))
if __name__=='__main__':
    main(Path(__file__).resolve().parent,[int(x) for x in sys.argv[1:]] or [2843,7301])

"""Collect both toolchains and rounds in stable order. No mixed-toolkit averaging."""
import csv
from itertools import product
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise ValueError("Requires assertions")
src = Path(__file__).resolve().parent
inputs = {v:Path(p) for v,p in zip((12,13),sys.argv[1:3])}
out = Path(sys.argv[3])
out.mkdir(exist_ok=True)
for name, files in [
    ('checks.csv', [p/f'checks{r}.csv' for p in inputs.values() for r in (0,1)]),
    ('static.csv', [p/'static.csv' for p in inputs.values()])]:
    raw, = set(p.read_bytes() for p in files)
    (out/name).write_bytes(raw)
header='rows kind cycle block slot mode level us_per_step'.split()
with (out/'times.csv').open('w',newline='') as out_file:
    w=csv.writer(out_file,lineterminator='\n')
    w.writerow(['nvcc',*header])
    for (v,p), n,k,r in product(inputs.items(),(200,400),range(3),range(2)):
        with (p/f'time-{n}-{k}-{r}.csv').open(newline='') as f:
            rows=csv.reader(f)
            assert next(rows)==header
            ordered=list(rows)
            assert len(ordered)==96
            for i,row in enumerate(ordered):
                assert [int(x) for x in row[:5]] == [n,k,r,i//8,i%8]
                w.writerow([v,*row])
for script,arg,name in [('check.py',out/'checks.csv','checks.txt'), ('times.py',out,'times.txt')]:
    body=subprocess.check_output([sys.executable,'-IB',src/script,arg])
    (out/name).write_bytes(body.replace(b'\r\n',b'\n'))
    print(name,'checked')

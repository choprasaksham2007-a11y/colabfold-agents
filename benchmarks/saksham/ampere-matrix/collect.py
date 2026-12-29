"""Combine separate process outputs. Keep original captures in their run directories."""
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('Run without -O')
left, right, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
header = 'L,padded,block,slot,tile,us_per_launch'
timing = ['toolkit,flip,' + header]
reports = set()
for version, path in [(12, left), (13, right)]:
    for flip in (0, 1):
        reports.add((path/f'correct_{flip}.csv').read_bytes())
    for length in (128, 400, 600):
        for flip in (0, 1):
            raw = (path/f'timing{length}_{flip}.csv').read_text().splitlines()
            assert len(raw) == 49 and raw[0] == header
            timing.extend(f'{version},{flip},{row}' for row in raw[1:])
if len(reports) != 1:
    raise ValueError('Correctness reports differ, inspect them before aggregating')
for name, contents in [('correct.csv', reports.pop()), ('timings.csv', ('\n'.join(timing)+'\n').encode())]:
    with (out/name).open('xb') as f:
        f.write(contents)

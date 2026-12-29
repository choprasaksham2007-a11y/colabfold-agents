"""Check the coverage of the isolated guard against host IEEE-754 conversion."""
from collections import Counter
import csv
from itertools import product
from math import isfinite, inf
from pathlib import Path
import struct
import sys

if not __debug__:
    raise ValueError('Assertions required')

values = [struct.unpack('<e', struct.pack('<H', n))[0] for n in range(65536)]
invalid = Counter('negative infinity' if v == -inf else 'other' for v in values if not isfinite(v))
assert invalid == {'negative infinity': 1, 'other': 2047}
pending = set(product((0,1,8,9,16), range(4), range(32)))
total = flags = 0
with Path(sys.argv[1]).open(newline='', encoding='ascii') as f:
    rows = csv.reader(f, strict=True)
    assert next(rows) == ['rows','mask','slot','checked','flagged']
    for line in rows:
        n, mask, slot, checked, flagged = map(int, line)
        pending.remove((n,mask,slot))
        assert checked == len(values)
        active = n >= 9 if slot & 2 else n >= 1
        want = invalid['other'] + int(mask != 1) * invalid['negative infinity']
        assert flagged == (want if active else 0), line
        total += checked
        flags += flagged
assert not pending and total == 41943040
assert flags == (2 * 16 + 2 * 32) * (4 * 2048 - 1)
print('All 65536 half patterns, 32 slots, four masks and five row counts passed')
print('Checks', total, 'flags', flags, 'live masked negative infinities accepted', 96)

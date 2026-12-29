"""Validate coverage, scalar controls and paired timing CSVs without CUDA."""
import csv
import math
from functools import lru_cache
from pathlib import Path
from statistics import median
import sys

if not __debug__:
    raise RuntimeError('Run without -O')
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
mask32 = 2**32 - 1


def sign_word(x):
    x = (x ^ (x >> 16)) * 0x7feb352d & mask32
    x = (x ^ (x >> 15)) * 0x846ca68b & mask32
    return (x ^ (x >> 16)) & 1


# For the signed-permutation cases, one floating-point output is an integer
# numerator divided by 16. All magnitudes are exactly representable in BF16.
def bf(num):
    if num == 0:
        return 0
    lead = abs(num).bit_length() - 1
    return (0x8000 if num < 0 else 0) | ((lead + 123) << 7) | ((abs(num) << (7-lead)) & 127)


table = {x: bf(x) for x in range(-28, 29)}


@lru_cache(None)
def controls(length):
    good = old = 14695981039346656037
    for r in range(length**2):
        signs = [sign_word(0x23412 + 64*r + j) for j in range(64)]
        high = r % 8 in (0, 5)
        for c in range(128):
            k = (73*c + 11) % 128
            flip = (k % 2) ^ signs[k//2] ^ (k % 5 == 0) ^ (c//3 % 2)
            z = 2*((r+3*c) % 17 - 8) + (c % 9) - 4
            normal = table[z + (8 if flip else -8)]
            good = (good ^ normal) * 1099511628211 % 2**64
            old = (old ^ (table[z] if high else normal)) * 1099511628211 % 2**64
    return good, old


def read(name):
    with (root/name).open(encoding='ascii', newline='') as stream:
        return list(csv.reader(stream))


def check_correct():
    rows = read('correct.csv')
    assert rows.pop(0) == 'L padded mode seed words different nan_words errors hash16 hash32'.split()
    sizes = [7, 16, 31, 47, 63, 64, 65, 71, 95, 96, 111, 127, 128, 129, 193, 255, 257, 320, 385, 400]
    expected = {(l, 8*math.ceil(l/8), k, l+13579) for k in range(4) for l in range(1, 34)}
    expected.update((l, 32*math.ceil(l/32), k, l+24680) for l in sizes for k in range(4 if l <= 71 else 1))
    assert len(rows) == len(expected) == 176
    words, cases = [0]*4, [0]*4
    diffs = nans = 0
    for row in rows:
        l, p, k, seed, count, diff, nan, errors = map(int, row[:8])
        a, b = (int(x, 16) for x in row[8:])
        expected.remove((l, p, k, seed))
        assert errors == 0 and count == l*l*128
        words[k] += count
        cases[k] += 1
        if k == 0:
            assert a == b and diff == 0
        if k in (1, 2):
            good, old = controls(l)
            assert b == good and a == (old if k == 2 else good)
        if k == 2:
            assert diff == 128*sum(i % 8 in (0, 5) for i in range(l*l))
        elif k == 3:
            assert nan == 128*len(range(0,l*l,7)) and diff <= nan
        else:
            assert diff == 0
        if k != 3:
            assert nan == 0
        diffs += diff
        nans += nan
    assert not expected
    for i, label in enumerate(('dense', 'permutation', 'overflow mix', 'nonfinite mix')):
        print(f'{label}: {cases[i]} cases, {words[i]} elements')
    print(f'all: {sum(cases)} cases, {sum(words)} elements, {diffs} raw differences, {nans} NaN positions')


def check_times():
    csv_rows = read('timings.csv')
    assert csv_rows.pop(0) == 'toolkit flip L padded block slot tile us_per_launch'.split()
    print('nvcc L blocks median16_us median32_us paired_delta_pct min_pct max_pct faster')
    for v in (12, 13):
        for length in (128,400,600):
            items = {16: [], 32: []}
            delta = []
            for flip in (0,1):
                for block in range(12):
                    times = {16: [], 32: []}
                    for slot in range(4):
                        t = 32 if (slot in (1,2)) ^ bool((block+flip)%2) else 16
                        row = csv_rows.pop(0)
                        assert list(map(int, row[:7])) == [v, flip, length, math.ceil(length/32)*32, block, slot, t]
                        us = float(row[7])
                        assert 0 < us < 1e6 and len(row) == 8
                        times[t].append(us)
                        items[t].append(us)
                    delta.append(100 * (sum(times[32])/sum(times[16]) - 1))
            print(v, length, len(delta), f'{median(items[16]):.3f} {median(items[32]):.3f}',
                  f'{median(delta):+.3f} {min(delta):+.3f} {max(delta):+.3f}', sum(x<0 for x in delta))
    assert not csv_rows


check_correct()
if len(sys.argv) < 3:
    check_times()

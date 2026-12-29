"""Independent integer reference for the mask, fallback bit, and support bitmap."""
import csv
import hashlib
import itertools
import struct
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise ValueError('Run without -O')
base = (0, -4, -4992, -4996, -5000, -5004, -6144, -8192)
shifts = base + (-65504, -32768, 16384, 65472)
biases = (-65504, -61440, -61408, 61408, 61440, 65504)
full = 65535


def decision(scores, threshold, fallback=False):
    live = sum(1 << t for t, value in enumerate(scores) if value)
    total = sum(scores)
    if fallback or not total:
        return full, 1, live
    selected = 0
    mass = 0
    for t in sorted(range(16), key=lambda i: -scores[i]):
        if selected.bit_count() >= 3 and 10*mass >= 7*total and 1600*scores[t] < threshold*total:
            break
        selected |= 1 << t
        mass += scores[t]
    return selected, 0, live


def half(num):
    try:
        return struct.unpack('<e', struct.pack('<e', float(num)))[0]
    except OverflowError:
        return float('-inf') if num < 0 else float('inf')


def expect(bias, pos, mode, thr):
    assert half(bias) == bias
    if mode < 9:
        step = 4 if bias in base else 32
        assert half(bias + step) == bias + step
        scores = [(64, 64*(i != pos), 64*(i == pos), 0, 32, 1, 1, 64*(i%2 == 0), 48)[mode]
                  for i in range(16)]
        scores[pos] *= 2**step
        return 3 * decision(scores, thr)
    scores = [64]*16
    if mode >= 200:
        scores[pos] -= mode-200
        return 3 * decision(scores, thr)
    removed = mode-100
    stock = decision(scores, thr)
    term = (-1 if bias < 0 else 1) * (64*64)
    first = half(bias + term)
    final = half(first-term)
    if not removed or final == bias:
        return 3 * stock
    if final > 0:
        scores[pos] = 0
        return stock + 2 * decision(scores, thr, True)
    scores[pos] -= removed
    return stock + decision(scores, thr, removed == 64) + decision(scores, thr, True)


def check(path):
    pending = set(itertools.product(shifts, range(16), range(9), (40, 50)))
    pending.update(itertools.product(biases, range(16), range(100, 165), (40, 50)))
    pending.update(itertools.product((-65504,), range(16), range(200, 265), (40, 50)))
    assert len(pending) == 18016
    counts, changes, trips = Counter(), Counter(), Counter()
    with path.open(newline='') as file:
        rows = csv.reader(file)
        assert next(rows) == 'lower,strong,layout,threshold,stock,bad0,live0,fused,bad1,live1,control,bad2,live2'.split(',')
        for row in rows:
            record = tuple(map(int, row))
            bias, pos, mode, thr = record[:4]
            pending.remove(record[:4])
            wanted = expect(*record[:4])
            assert record[4:] == wanted, (record, wanted)
            group = ('original' if bias in base else 'extended') if mode < 100 else (
                'intentional' if mode >= 200 else 'cancel')
            counts[group] += 1
            changes[(group,thr)] += int(record[4] != record[7])
            trips[group] += int(record[8] != record[11])
            assert record[4] == record[10]
            if bias == -65504 and pos == 0 and mode in (163, 164, 263, 264) and thr == 40:
                print(mode, ' '.join(f'{a:#06x} bad={b} live={c:#06x}'
                                    for a,b,c in (record[4:7], record[7:10], record[10:13])))
    assert not pending
    for group in ('original', 'extended', 'intentional', 'cancel'):
        print(group, counts[group], 'mask differences at 40 / 50',
              changes[group,40], changes[group,50], 'fallback flag changes',trips[group])
    print('cases', sum(counts.values()), 'stock vs revised mask differences', sum(changes.values()))
    print('stock vs control mask differences 0')
    print('SHA256', hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    check(Path(sys.argv[1]))

"""Summarize paired CUDA event timings without loading any GPU library."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median
import sys


def load(filename):
    samples = defaultdict(lambda: defaultdict(dict))
    with filename.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            tag = tuple(int(row[k]) for k in ('seed', 's', 'n', 'width'))
            pair = samples[tag][int(row['batch'])]
            name, value = row['variant'], float(row['us'])
            if name in pair or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid measurement for {tag} {name}')
            pair[name] = value, int(row['position']), int(row['repeats'])
    if not samples:
        raise ValueError('Empty file')
    return samples


def summarize(filename):
    wins = total = 0
    cases = load(filename)
    required = {(200, 200), (200, 400), (1, 200), (1, 400), (1, 1400)}
    if len(cases) != len(required) or {(s, n) for _, s, n, _ in cases} != required:
        raise ValueError('Unexpected set of cases')
    if len({seed for seed, _, _, _ in cases}) != 1:
        raise ValueError('Mixed seeds')
    for (seed, s, n, width), batches in cases.items():
        if set(batches) != set(range(24)) or width != 384:
            raise ValueError('Missing batches or inconsistent width')
        for idx, group in batches.items():
            if set(group) != {'Old', 'Proposed', 'Plane'}:
                raise ValueError(f'Incomplete batch {idx}')
            if sorted(x[1] for x in group.values()) != [0, 1, 2]:
                raise ValueError(f'Invalid order for batch {idx}')
            for name, (_, position, repeats) in group.items():
                if repeats != (12 if s == 200 else 120):
                    raise ValueError(f'Unexpected repeats in batch {idx}')
                if position + batches[idx ^ 1][name][1] != 2:
                    raise ValueError(f'Incorrect reversed order in batch {idx}')
        def times(name):
            return [batches[j][name][0] for j in range(24)]
        old, proposed, plane = map(times, ('Old', 'Proposed', 'Plane'))
        reductions = [100*(1 - b/a) for a, b in zip(old, proposed)]
        better = sum(x > 0 for x in reductions)
        if s == 200:
            wins += better
            total += len(reductions)
        print(f'{seed:4} {s:3} {n:4} {median(old):9.2f} {median(proposed):9.2f} '
              f'{median(plane):9.2f} {median(reductions):+8.2f}% {better:2}/24')
    return wins, total


if __name__ == '__main__':
    files = list(map(Path, sys.argv[1:])) or sorted(Path(__file__).parent.glob('broadcast-*.csv'))
    if not files:
        sys.exit('No recordings')
    print('seed   S    N    old_us     PR_us  plane_us    paired  PR wins')
    results = [summarize(f) for f in files]
    print(f'S=200, PR faster in {sum(x for x, _ in results)}/{sum(y for _, y in results)} paired batches.')

"""Report medians of paired time reductions in independent process runs."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median
from math import isfinite
import sys


def summarize(path):
    grouped = defaultdict(list)
    with path.open(newline="") as fp:
        for row in DictReader(fp):
            assert int(row["seed"]) == int(path.stem.split("-")[-1])
            key = row["kernel"], int(row["rows"]), int(row["width"]), int(row["y_offset"])
            old, new = float(row["old_us"]), float(row["new_us"])
            assert old > 0 and new > 0 and isfinite(old) and isfinite(new)
            assert int(row["batch"]) == len(grouped[key])
            grouped[key].append((int(row["new_first"]), old, new))
    shapes = [(4096,64,0), (40000,64,0), (160000,64,0), (160000,128,0), (262144,128,0), (40000,64,1)]
    assert set(grouped) == {(op, *s) for op in ("addK", "addBiasK") for s in shapes}
    results = {}
    for key, pairs in grouped.items():
        assert len(pairs) == 24
        assert all({a[0], b[0]} == {0, 1} for a, b in zip(pairs[::2], pairs[1::2]))
        gains = [100 * (1 - new / old) for first, old, new in pairs]
        results[key] = median(gains), sum(g > 0 for g in gains)
    return results


if __name__ == "__main__":
    files = list(map(Path, sys.argv[1:])) or sorted(Path(".").glob("grid-*.csv"))
    results = [summarize(path) for path in files]
    print("Median paired time reduction (%) and wins/24 by process")
    print("Kernel       rows width skew   " + "   ".join(f"{p.stem:>10}" for p in files))
    for key in sorted(results[0]):
        print("%-10s %6d %5d %3d    " % key + "   ".join("%+6.2f [%2d]" % r[key] for r in results))

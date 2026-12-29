"""Summarize captured CUDA graph triplets with an identical-grid control."""
from collections import defaultdict
from csv import DictReader
from itertools import permutations
from math import isfinite, sqrt
from pathlib import Path
from statistics import median


def load(path):
    data = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as fp:
        for row in DictReader(fp):
            assert int(row["seed"]) == int(path.stem.split("-")[-1])
            key = row["kernel"], int(row["rows"]), int(row["width"])
            vals = [float(row[k]) for k in ("base0_us", "base1_us", "test_us")]
            assert all(t > 0 and isfinite(t) for t in vals)
            group = data[key][int(row["round"])]
            assert row["order"] not in group
            group[row["order"]] = vals
    stats = {}
    for key, rounds in data.items():
        assert set(rounds) == set(range(4))
        gains, controls = [], []
        for orders in rounds.values():
            assert set(orders) == set(map("".join, permutations("012")))
            for a, b, c in orders.values():
                gains.append(100 * (1 - c / sqrt(a * b)))
                controls.append(100 * (1 - b / a))
        stats[key] = median(gains), median(controls), sum(x > 0 for x in gains)
    assert set(stats) == {(kernel, *s) for kernel in ("addK", "addBiasK")
                          for s in ((160000,64), (160000,128), (262144,128))}
    return stats


if __name__ == "__main__":
    paths = sorted(Path(".").glob("graph-*.csv"))
    results = [load(p) for p in paths]
    print("Median reductions (%) vs two baselines, control (%), wins/24")
    print("Kernel        rows width   " + "   ".join(f"{p.stem:>18}" for p in paths))
    for key in sorted(results[0]):
        print("%-10s %7d %5d    " % key + "   ".join("%+6.2f %+6.2f [%2d]" % r[key] for r in results))

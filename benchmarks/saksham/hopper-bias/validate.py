"""Fail on missing cases, changed controls or unexpected spills in the supplied C351 reports."""
from itertools import product
from pathlib import Path
import csv
import re
import sys


def load(path, family, flags, variants):
    data={}
    with path.open(newline="",encoding="utf8") as fp:
        for row in csv.DictReader(fp):
            if (row["build"],row["family"],row["flags"])!=("351",family,flags):
                raise ValueError(f"Unexpected provenance in {path}")
            k=tuple(int(row[t]) for t in ("last","expf","row_heads","bt","split"))
            v=row["variant"]
            if v not in variants or (k,v) in data:
                raise ValueError(f"Unexpected or duplicate {k} {v}")
            word_hash=row["code_words_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", word_hash):
                raise ValueError("Bad instruction hash")
            vals=tuple(int(row[t]) for t in ("non_nop","mma","arrive","depbar","ldl","stl","stack_bytes",
                                            "spill_store_bytes","spill_load_bytes","registers"))
            if min(vals)<0 or vals[0]==0:
                raise ValueError("Invalid instruction counts")
            data[k,v]=vals+(word_hash,)
    if family=="primary":
        cases=set(product((16,32,48,64),(226,),(0,1),(0,1),(0,)))
    else:
        cases=set(product((16,32,48,64),(224,227),(0,1),(0,1),(0,)))
        cases.update(product((16,32,48,64),(224,),(1,),(0,1),(1,)))
        cases.update(product((48,),(228,),(1,),(0,1),(0,)))
    if set(data)!=set(product(cases,variants)):
        raise ValueError(f"Case coverage mismatch in {path}")
    return data


def check(root, neighbors):
    passes=[]
    for flags in ("normal","lineinfo"):
        rows=load(root/f"C351-{flags}.csv","primary",flags,("base","off","on"))
        passes.append(rows)
        for (k,v),before in rows.items():
            if v!="base":
                continue
            off,on=rows[k,"off"],rows[k,"on"]
            if before!=off:
                raise ValueError(f"Default changed {k}")
            last,exp,rh,bt,split=k
            if bt or last not in (32,64):
                if before!=on:
                    raise ValueError(f"Unexpected change {k}")
                continue
            if before[4:10]!=(1,1,8,4,4,96) or on[4:10]!=(0,0,0,0,0,96):
                raise ValueError(f"Spill change mismatch {k}")
            if before[1:4]!=on[1:4] or on[1:4]!=(44 if last==32 else 48,17,17):
                raise ValueError(f"Matrix or barrier counts changed {k}")
            if before[0]<=on[0] or before[-1]==on[-1]:
                raise ValueError(f"Unexpected instruction delta {k}")
    if passes[0]!=passes[1]:
        raise ValueError("Compiler pass disagreement")
    print("PASS all 16 defaults, 12 enabled controls, four spill removals, two compiler passes")
    if neighbors:
        rows=load(root/"C351-neighbors.csv","neighbors","normal",("base","on"))
        if any(rows[k,"base"]!=rows[k,"on"] for k,v in rows):
            raise ValueError("Neighbor drift")
        print("PASS all 42 adjacent sparse forms unchanged with the switch enabled")


if __name__=="__main__":
    check(Path(__file__).resolve().parent,"--primary-only" not in sys.argv)

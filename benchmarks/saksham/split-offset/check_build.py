"""Isolate the two offset variants in C351. No application build or device required."""
import argparse
import csv
from hashlib import sha1, sha256
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"hopper-bias"))
import build_check as bc

AFTER = "44e4945cd22007133354d2645f2d3699df9a22b85bf5c4a58b061d5d50c83545"
TARGETS = {(48, 224, 1, bt, 1) for bt in (0, 1)}
FORMS = {"target": 2, "neighbors": 42, "primary": 16}


def sources(repo, history):
    filename = "af3/src/flash90.cuh"
    ref, digest, _ = bc.REVISIONS["351"]
    original = subprocess.check_output(["git", "-C", str(history or repo), "show",
                                        ref + ":" + filename]).decode()
    candidate = (repo/filename).read_text(encoding="utf-8")
    dep = (repo/"af3/src/flash.cuh").read_text(encoding="utf-8").encode()
    if sha256(original.encode()).hexdigest() != digest or sha256(candidate.encode()).hexdigest() != AFTER:
        raise ValueError("Unexpected kernel header")
    if sha1(b"blob "+str(len(dep)).encode()+b"\0"+dep).hexdigest() != "f37635bf3c88675adbff5742566e1657c1b13126":
        raise ValueError("Unexpected helper header")
    return original, candidate, dep.decode().splitlines()


def isolate(src, dep, family):
    body = bc.isolated(src, dep, "primary" if family == "primary" else "neighbors")
    if family == "target":
        body = "".join(line for line in body.splitlines(keepends=True)
                       if not line.startswith("template __global__ void") or "K<48,true,224,true," in line)
    if body.count("template __global__ void") != FORMS[family]:
        raise ValueError("Unexpected instantiation count")
    return body


def verify(data, family):
    base, off, on = (data[key] for key in ("base", "off", "on"))
    if len(base) != FORMS[family] or base != off or base.keys() != on.keys():
        raise ValueError("Default changed or missing variants")
    targets = TARGETS if family != "primary" else set()
    changed = {key for key in base if on[key] != base[key]}
    if changed != targets:
        raise ValueError(f"Unexpected change set {changed}")
    for key in sorted(changed):
        a, b = base[key], on[key]
        # 1 LDL / 1 STL, stack 8, store 8, load 8, unchanged 96 registers.
        if a[4:10] != (1, 1, 8, 8, 8, 96) or b[4:10] != (0, 0, 0, 0, 0, 96):
            raise ValueError((key, a, b))
        if a[1:4] != b[1:4] or a[1:4] != (84, 32, 30) or a[0] <= b[0]:
            raise ValueError((key, a, b))
        print("BT", key[3], a[:-1], "->", b[:-1])
    print(f"PASS {len(base)} defaults identical, {len(changed)} targets, {len(base)-len(changed)} unchanged controls")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", type=Path)
    cli.add_argument("--family", choices=FORMS, default="target")
    cli.add_argument("--flags", choices=["normal", "lineinfo"], default="normal")
    cli.add_argument("--read-only", action="store_true", help="check cached compiler outputs")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Python assertions must be enabled")
    original, candidate, dep = sources(args.repo, args.history)
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for variant in ("base", "off", "on"):
        stem = args.output / f"{args.family}-{args.flags}-{variant}"
        body = isolate(original if variant == "base" else candidate, dep, args.family)
        if variant == "on":
            body = "#define AF3_FL8_SPLIT_MASK_OFFSET 1\n" + body
        if args.read_only:
            if stem.with_suffix(".cu").read_text() != body:
                raise ValueError("Cached source differs")
        else:
            print("Compiling", stem.name, flush=True)
            bc.compile_source(body, stem, "base", args.flags)
        data[variant] = bc.parse(stem)
    verify(data, args.family)
    with (args.output/f"{args.family}-{args.flags}.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("mode last expf rh bt split non_nop mma arrive depbar ldl stl stack stores loads reg hash".split())
        for variant, rows in data.items():
            for key, counts in sorted(rows.items()):
                writer.writerow([variant, *key, *counts])


if __name__ == "__main__":
    main()

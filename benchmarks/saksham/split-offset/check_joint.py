"""Check the two opt-in changes together, against their standalone instructions."""
import argparse
import hashlib
from pathlib import Path
import subprocess

from check_build import bc, FORMS, TARGETS, sources, isolate

FIRST = "d44082db2c8e78a70dfe28161b27c1a5c46e66c7"
COMBINED = "c90e7e9203197ef791198c1c5c04814c4118a9c8c3838b453d22a18b76cc68bc"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("first", type=Path, help="directory containing #1173 primary-normal builds")
    cli.add_argument("second", type=Path, help="directory containing split-offset neighbors-normal builds")
    cli.add_argument("--history", type=Path)
    cli.add_argument("--read-only", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Python assertions must be enabled")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    original, second, dep = sources(args.repo, args.history)
    first = subprocess.check_output(["git", "-C", str(args.history or args.repo), "show",
                                     FIRST + ":af3/src/flash90.cuh"]).decode()
    if hashlib.sha256(first.encode()).hexdigest() != bc.REVISIONS["351"][2]:
        raise ValueError("Expected the #1173 source")
    for filename, source in zip(("split", "original", "xor"), (second, original, first)):
        (out/filename).write_text(source)
    merged = subprocess.check_output(["git", "merge-file", "-p", "split", "original", "xor"],
                                     cwd=out).decode()
    if hashlib.sha256(merged.encode()).hexdigest() != COMBINED:
        raise ValueError("Unexpected combined source")
    for family in ("primary", "neighbors"):
        body = "#define AF3_FL8_SPLIT_MASK_OFFSET 1\n#define AF3_FL8_BIAS_XOR 1\n"
        body += isolate(merged, dep, family)
        stem = out/(family+"-both")
        if not args.read_only:
            print("Compiling", family, flush=True)
            bc.compile_source(body, stem, "base", "normal")
        if stem.with_suffix(".cu").read_text() != body:
            raise ValueError("Mismatched cached build")
        both = bc.parse(stem)
        if family == "primary":
            template = args.first/"351-primary-normal-{}"
            expect = {(n, 226, rh, 0, 0) for n in (32, 64) for rh in (0, 1)}
        else:
            template = args.second/"neighbors-normal-{}"
            expect = TARGETS
        sole, base = (bc.parse(template.with_name(template.name.format(mode))) for mode in ("on", "base"))
        if both != sole or both.keys() != base.keys() or len(both) != FORMS[family]:
            raise ValueError("Interaction or missing variant")
        changed = {key for key in both if both[key] != base[key]}
        if changed != expect:
            raise ValueError(f"Unexpected change set {changed}")
        print(f"PASS {family}, {len(both)} match standalone, {len(changed)} changed vs C351")


if __name__ == "__main__":
    main()

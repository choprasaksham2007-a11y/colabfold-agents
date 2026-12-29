"""Get exactly the two C349 CUDA kernels and the upstream vector launchers."""
from hashlib import sha256
from pathlib import Path
import argparse
import subprocess

BASE = "ba5b49a73747bd73c1c47f985e740542d03ba6f2"
FASTER = "4197221045fa11f9ad18d84858a5ceb03a13546a"


def read(repo, ref, path):
    if ref is None:
        return (repo / path).read_text(encoding="utf-8")
    return subprocess.check_output(["git", "-C", str(repo), "show", ref + ":" + path]).decode()


def get_source(repo, working=False):
    path = "af3/src/elementwise.cuh"
    common = read(repo, None if working else BASE, "af3/src/common.cuh")
    left = read(repo, None if working else BASE, path)
    right = left if working else read(repo, FASTER, path)
    blocks, = [line for line in common.splitlines() if line.startswith("inline unsigned blocks(")]
    assert blocks == "inline unsigned blocks(size_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }"
    start, split, end = "__global__ void addK(", "// Match each vector path", "__global__ void symmetriseK("
    kernels = left[left.index(start):left.index(split if working else end)]
    launchers = right[right.index(split):right.index(end)]
    if sha256(kernels.encode()).hexdigest() != "4236939d676b2e8f81b8821844b8f2525d217809af14b48609faf06bd011c712":
        raise ValueError("Unexpected device code")
    if sha256(launchers.encode()).hexdigest() != "cfbbfe130678e2ae01f36f624f18d02045fa58915bef2ccfe4518c17a15f5996":
        raise ValueError("Unexpected host launchers")
    return blocks + "\n" + kernels + launchers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--working", action="store_true", help="use patched working tree")
    opts = parser.parse_args()
    code = get_source(opts.repo, opts.working)
    opts.output.write_text(code, encoding="utf-8", newline="\n")
    print("Combined SHA256", sha256(code.encode()).hexdigest())

"""Instrument only the host launch syntax for independent C++ grid checks."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from extract import get_source

HEADER = r"""
#include <cassert>
#include <cstdint>
#include <iostream>
using std::size_t;
unsigned STREAM = 123, calls = 0;
unsigned last_grid, last_block;
float *last_dst;
const float *last_src;
size_t last_rows;
int last_width;
auto record(unsigned grid, unsigned block, unsigned shmem, unsigned stream) {
    assert(shmem == 0 && stream == STREAM);
    last_grid = grid;
    last_block = block;
    return [](float *y, const float *x, size_t r, int w = 0) {
        ++calls;
        last_dst = y; last_src = x; last_rows = r; last_width = w;
    };
}
"""
TEST = r"""
int main() {
    alignas(16) float a[4]{}, b[4]{};
    unsigned cases = 0;
    for (size_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 7ULL, 17ULL, 63ULL, 64ULL,
            65ULL, 127ULL, 255ULL, 256ULL, 257ULL, 1023ULL, 1024ULL, 1025ULL,
            40000ULL, 160000ULL, 262144ULL, 16777216ULL, 2147483647ULL,
            4294967295ULL, 4294967296ULL, 4294967297ULL}) {
        for (int c : {1,2,3,4,5,7,8,12,16,31,32,33,60,63,64,65,68,127,128,129,255,256,257,384,512}) {
            const size_t total = rows * c;
            // Restrict to representable scalar launch sizes on this device.
            if ((total + 255) / 256 > 2147483647ULL) continue;
            for (int oy = 0; oy < 4; ++oy) for (int ox = 0; ox < 4; ++ox) {
                for (bool bias : {false, true}) {
                    calls = 0;
                    if (bias) launchAddBiasK(a + oy, b + ox, rows, c);
                    else launchAddK(a + oy, b + ox, total);
                    assert(calls == 1 && last_block == 256);
                    assert(last_dst == a+oy && last_src == b+ox);
                    assert(last_rows == (bias ? rows : total) && last_width == (bias ? c : 0));
                    const size_t units = !oy && !ox && (bias ? size_t(c) : total) % 4 == 0 ? 4 : 1;
                    const size_t capacity = size_t(last_grid) * last_block * units;
                    assert(capacity >= total && capacity - total < last_block * units);
                    ++cases;
                }
            }
        }
    }
    std::cout << "PASS " << cases << " host launches\n";
}
"""

def generate(repo, working):
    src = get_source(repo, working)
    blocks, kernels = src.split("__global__ void addK(", 1)
    helpers = kernels[kernels.index("inline void launchAddK("):]
    for name in ("addK", "addBiasK"):
        assert helpers.count(name + "<<<") == 1
        helpers = helpers.replace(name + "<<<", "record(")
    helpers = helpers.replace(">>>(", ")(")
    return HEADER + blocks + helpers + TEST


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--working", action="store_true")
    p.add_argument("--compiler", default="g++")
    opts = p.parse_args()
    with TemporaryDirectory() as tmp:
        src_path = Path(tmp, "host.cpp")
        exe = Path(tmp, "grid-test")
        src_path.write_text(generate(opts.repo, opts.working), encoding="utf-8")
        subprocess.run([opts.compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
                        str(src_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)

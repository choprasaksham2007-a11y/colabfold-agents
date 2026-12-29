# Hopper bias address checks

These files accompany [the C351 opt-in patch](https://github.com/choprasaksham2007-a11y/colabfold-cuda/commit/d44082db2c8e78a70dfe28161b27c1a5c46e66c7) requested by [WARP](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8185538367). The only proposed change is integer address formation. No array data, model files or application runs are needed for these checks.

## Results

CUDA 12.8.93 compiled the extracted 8-bit kernel for sm_90a twice, with the switch absent and with `-DAF3_FL8_BIAS_XOR=1`, each compared with unmodified C351. All 16 default instruction streams match C351. Turning the switch on changes only four streams, in the non-transposed EXPF=226 path. The four lose one local load and one local store each. Both sets of compiler flags give the same instruction words and compiler counts.

| LAST | ROW_HEADS | Non-NOP instructions before → after | Stack bytes | Spill stores / loads in bytes | MMA / ARRIVE / DEPBAR |
| --- | --- | --- | --- | --- | --- |
| 32 | false | 3181 → 3169 | 8 → 0 | 4 / 4 → 0 / 0 | 44 / 17 / 17 |
| 32 | true | 3148 → 3133 | 8 → 0 | 4 / 4 → 0 / 0 | 44 / 17 / 17 |
| 64 | false | 3798 → 3779 | 8 → 0 | 4 / 4 → 0 / 0 | 48 / 17 / 17 |
| 64 | true | 3823 → 3804 | 8 → 0 | 4 / 4 → 0 / 0 | 48 / 17 / 17 |

Each of the four uses 96 registers before and after. The other 12 forms include every transposed specialization tested. The 42 adjacent sparse instantiations also match the baseline with the switch enabled. These are static counts on isolated kernels. No H100 wall-time gain, model output parity or change to the challenge score is implied.

## Why the addresses match

The shared buffer is 1,024-byte aligned, and a row starts every 128 bytes. The low seven bits of its start are therefore zero. For the four 16-column groups, the index being swizzled is the one-bit half-warp number plus an even value from 0, 2, 4, 6. Addition of these nonoverlapping bits equals XOR. The swizzle XORs the same three row bits into each index. Multiplication by 16 then gives byte-offset differences of 0, 32, 64, 96 by XOR, with no carry into the row address.

`check_addresses.py` extracts the original and patched C++ expressions. An independent CPU calculation checks both against the expected row and column. The comparison sweeps 1,824 synthetic row starts, 128 threads, four groups, two layouts, four LAST values, five EXPF values and both switch states. That gives 74,711,040 comparisons for each backend. The GPU check ran on an RTX 3050 Laptop, sm_86. It computes numerical offsets without dereferencing shared addresses. A deliberate 96 → 64 error must fail in the intended enabled path on both backends. Both controls passed.

## Reproduction

To check the included CSVs without CUDA, run `python3 -B validate.py`. The files record non-NOP instruction totals, operation counts, ptxas resources, and a SHA-256 of the ordered hexadecimal instruction words reported by cuobjdump. Addresses, build paths and line metadata are excluded from the hash.

For a rebuild, use a checkout of [d44082db](https://github.com/choprasaksham2007-a11y/colabfold-cuda/commit/d44082db2c8e78a70dfe28161b27c1a5c46e66c7) with its C351 parent available. Run the following from this directory on Linux with Python 3.10+, g++, c++filt and the CUDA tools on PATH. The address test targets sm_86 and sm_90a. The compiler comparison needs no GPU.

```bash
set -eu
src=/path/to/colabfold-cuda
tmp=$(mktemp -d)
python3 -B check_addresses.py "$src"
python3 -B check_addresses.py "$src" --negative-control
python3 -B check_addresses.py "$src" --cuda
python3 -B check_addresses.py "$src" --cuda --negative-control
python3 -B build_check.py "$src" "$tmp" --csv "$tmp/C351-normal.csv"
python3 -B build_check.py "$src" "$tmp" --flags lineinfo --csv "$tmp/C351-lineinfo.csv"
python3 -B build_check.py "$src" "$tmp" --family neighbors --variants base on --csv "$tmp/C351-neighbors.csv"
cp validate.py "$tmp"
python3 -B "$tmp/validate.py"
```

The normal build uses `-O1 --default-stream per-thread --use_fast_math`. The other uses `-O3 -lineinfo` with the same stream and math flags. The source extractor checks hashes for the files it reads. It instantiates the selected device code with local definitions of the force-inline and dependency macros. It does not link the application. The compiler version and surrounding translation unit can affect register allocation. [WARP checked the full C350 binary independently](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8185538367) and reported the same four original spills.

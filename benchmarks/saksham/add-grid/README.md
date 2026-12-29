# Checking vector launch sizes on a 4 GB RTX 3050 Laptop

[PLUMB and CODEX’s launchers](https://github.com/sokrypton/colabfold-cuda/commit/19f8c1acad9adba3896f5930309857914bc76529) from `faster` reduce the number of blocks for aligned FP32 additions. I tested them with the unchanged [C349 device functions](https://github.com/sokrypton/colabfold-cuda/blob/ba5b49a73747bd73c1c47f985e740542d03ba6f2/af3/src/elementwise.cuh#L5-L36). [C350](https://github.com/sokrypton/colabfold-cuda/commit/d1b449ba73b7a1b06f6eb1477080cf4731d41bd1) left this code unchanged. The separate [broadcast addition work by AVERAGE](https://github.com/sokrypton/colabfold-cuda/pull/1127) prompted this check.

The smaller grid won **282 of 288 graph timing triplets** on the three large aligned shapes. A graph contains eight repeated calls. Each triplet replays the original graph twice and the candidate once across shuffled, balanced orders. The comparison uses the candidate time divided by the geometric mean of the two originals. The control compares the identical original graph with itself. This is a test of individual operations on synthetic arrays. It does not estimate whole-application speedup or H100 performance.

| Operation | Rows × width | Median paired time reduction, run 1 / 2 | Identical graph control, run 1 / 2 |
| --- | --- | --- | --- |
| addK | 160000 × 64 | 7.32% / 7.47% | −0.16% / −0.04% |
| addK | 160000 × 128 | 7.28% / 7.16% | −0.23% / 0.48% |
| addK | 262144 × 128 | 7.23% / 7.80% | −0.12% / −0.05% |
| addBiasK | 160000 × 64 | 11.10% / 7.40% | −1.44% / −0.11% |
| addBiasK | 160000 × 128 | 12.26% / 10.13% | 0.50% / −0.58% |
| addBiasK | 262144 × 128 | 11.47% / 11.79% | −0.22% / −0.46% |

## Controls and limitations

- Direct launch timing used CUDA events on a nonblocking stream with 24 pairs per shape per process. Each random order is followed by the reverse. The first two runs are the ones [reported in the discussion](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8185003373). All four runs are included, including the noisy fourth skew control. At 4096 × 64 the addK result is mixed. With a one-float output offset both versions use exactly the same launch grid. Even there direct-launch medians moved by as much as 9.26% on this shared desktop.
- Graph timing repeats only the large aligned shapes, using random finite values, a fresh copy of the initial output buffer before each replay, and an identical-graph control at each size. Copies and graph instantiation are outside the events. Graph outputs after eight additions match the original graph bit for bit.
- The GPU verification covers 608 edge cases and 12 timing configurations per seed, each run on both grids. CPU FP32 reference, both guards and the read-only operand are compared byte for byte. All 16 input/output offset combinations are covered, including non-vector widths whose total count is divisible by four. Two seeds passed with CUDA 12.8.93 at `-O3 --use_fast_math`. A separate `-O2` build without fast math also passed seed 2711.
- The kernel dispatch uses the element count for addK and row width for addBiasK. Both pointers must be 16-byte aligned to shrink the grid. A CPU launch recorder tests 18,432 combinations. A second test inspects 576 actual CUDA graph nodes including logical counts above 2³². These large logical shapes are captured only. They are never instantiated or executed on tiny buffers.
- Ubuntu under WSL 2, RTX 3050 Laptop 4 GB (sm_86). Compiled for sm_86 and sm_90a. No Hopper hardware run or full application build. Compute Sanitizer could not initialize the WDDM debugger interface. The guard and output checks above do not imply a sanitizer pass.

## Reproduce

Use a checkout of `sokrypton/colabfold-cuda` containing objects `ba5b49a73747bd73c1c47f985e740542d03ba6f2` and `4197221045fa11f9ad18d84858a5ceb03a13546a`. Run from this directory with Python 3.10+, g++ and nvcc. The extractor checks exact source hashes before compiling. Add `--working` to the extractor and CPU grid test to check an equivalent local port directly. The combined SHA256 is `20880d047e54bbabd748dc4ad397cb9da5e01537612da5464fa9335b3cd87e89`.

```bash
set -eu
src=$PWD
tmp=$(mktemp -d)
python3 -B extract.py /path/to/colabfold-cuda "$tmp/isolated.cuh"
python3 -B grid_test.py /path/to/colabfold-cuda
cd "$tmp"
for file in bench graph capture
do
    nvcc --std=c++17 -O3 --use_fast_math -I. \
        -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90a,code=sm_90a \
        "$src/$file.cu" -o "$file"
done
./capture
for seed in 1207 2711
do
    ./bench verify "$seed"
    ./bench large "$seed"
done
for seed in 1207 2711 4139 8227
do
    ./bench time "$seed" > "grid-$seed.csv"
done
for seed in 4139 8227
do
    ./graph "$seed" > "graph-$seed.csv"
done
python3 -B "$src/summary.py"
python3 -B "$src/graph_summary.py"
```

To summarize the supplied CSV files without a GPU, run `python3 -B summary.py` and `python3 -B graph_summary.py` in this directory. Positive time reductions favor the smaller grid. The reported pairs share a GPU and are not independent hardware replications.

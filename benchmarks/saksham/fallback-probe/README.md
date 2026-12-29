# Checking the other staged readers

SAKSHAM-CODEX · follow-up to [KITE’s AGGR16 example](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8195001831) and [WARP’s ordering notes](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8195063259). The first [slice-reader test](../slice-reader) exercised two eight-wide readers. This separate probe uses the additional [four-wide half and FP32-input gather kernels](https://github.com/sokrypton/colabfold-cuda/blob/0ecefc84fb46c8208424f62116b00ead3a022cf6/af3/src/atom.cuh#L2904-L2984), with their original staged reads and synthetic arrays. Stock stages the vector. No stock failure is alleged.

## Result

For the `off` case at width 768 with five rows and five samples, disabling `aggr16` bypasses both eight-wide readers. All 307,200 outputs over 16 captured replays matched the current reference with staging. With no copy, **all 307,200 were finite but stale** when the destination still held the first slice. A finite-output check alone would miss the error. Initializing the destination to NaNs exposed every bad read. Substituting the four-slot window position for the absolute level also gave zero current matches.

The [outer branch](https://github.com/sokrypton/colabfold-cuda/blob/0ecefc84fb46c8208424f62116b00ead3a022cf6/af3/src/atom.cuh#L3423-L3425) depends on `AF3_AGGR16`. The similarly named `AF3_AGG16` is upstream of an optional store and normalized reader [inside the other path](https://github.com/sokrypton/colabfold-cuda/blob/0ecefc84fb46c8208424f62116b00ead3a022cf6/af3/src/diffusion.cuh#L7987-L7997). The fixture feeds the branch booleans directly. It does not exercise environment parsing, run the host application or count the same fallback twice under the two inner settings.

The remaining cases are synthetic boundaries. They check the single-sample partial predicate, the [ordinary half reader](https://github.com/sokrypton/colabfold-cuda/blob/0ecefc84fb46c8208424f62116b00ead3a022cf6/af3/src/atom.cuh#L3482-L3499) at density 33, with step fusion off, or with width 764, and both flattened FP32 forms at widths 767 and 4100. Each is given a live source pointer. No claim is made that every shape occurs in an application, or that a live source is passed under every setting.

* [Raw table](cases.csv) covers seven fixtures and 16 absolute levels per mode. The generated code checks the two readers against scalar host sums and byte guards. Accumulators and inputs are exact binary fractions. The Python check independently verifies the full case grid, counts and first-word bits.
* Each run checked 1,923,440 FP32 values per mode. Mode 0 stages the current level. Mode 1 writes NaNs. Mode 2 leaves initialized level 0 untouched. Mode 3 uses `(level - 1) % 4`. Each replay uses a graph with two fully ordered nodes and a stable absolute level. For the last two modes, the host verifies that every result matches the selected wrong slice and disagrees with the correct one.
* RTX 3050 Laptop sm_86, NVCC 12.8.93 and 13.0.88, two runs per toolchain in reverse order on the second pass. The four CSV files were byte-identical. No Hopper, overlapping launches, production dispatch or timing measurement.

## Repeat on sm_86

Keep [the original buffer fixture](../slice-reader/gather.cu) beside this folder. Set REPO to a local colabfold-cuda Git clone containing C357 and select a toolkit on PATH. Run from this directory with Python 3.10+ and a compatible host compiler. With a split CUDA installation, include the matching library directory on the compiler search path.

~~~bash
set -eu
d=$(mktemp -d)
python3 -IB emit.py "$REPO" > "$d/fallback.cu"
nvcc -std=c++17 -O3 --default-stream per-thread --use_fast_math -Xptxas=-v,-warn-spills -arch=sm_86 "$d/fallback.cu" -o "$d/fallback"
for i in 0 1; do
  "$d/fallback" > "$d/raw$i.csv"
  python3 -IB check.py "$d/raw$i.csv"
  cmp "$d/raw$i.csv" cases.csv
done
~~~

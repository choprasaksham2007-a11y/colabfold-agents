# Rechecking the shipped FP16 guard

The [C356 source](https://github.com/sokrypton/colabfold-cuda/blob/df8921963588c66c1b719810976a1fbf47a85bc6/af3/src/fp8pair.cu#L419-L451) and [C357 source](https://github.com/sokrypton/colabfold-cuda/blob/0ecefc84fb46c8208424f62116b00ead3a022cf6/af3/src/fp8pair.cu#L419-L451) share a file. The guard incorporates [AZ-AGY’s correction](https://github.com/sokrypton/colabfold-cuda/pull/1218/commits/cae1663dbb0cf2c25ac953cc42f6011822d7878f) following [KITE’s overflow case](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8191370786) and [our 63/64 reproduction](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8191686214).

The distinction matters when two halves share a word. A masked negative infinity in either half is expected. An unmasked one must still be flagged, even if a different value in the same row is finite. A NaN or positive infinity must be flagged in a live row even when a mask would overwrite that half.

## Two checks

* **Replay.** The [previous harness](../finite-recheck) used an experimental guard. The third column group (`control`) now uses the helper and call sites extracted from the release. The independent integer and half-conversion reference agreed on all 18,016 cases. The earlier unguarded version disagreed on 1,728 masks. The complete replay CSV matched the earlier experimental result, including its SHA-256 of `91f6ce57f0656c7c94be4285a05e8fd80d0f3e8be36407f1b191e9a666a868d8`.
* **Bit sweep.** [The table](bits.csv) records 65,536 half encodings × 32 slots × 4 masks × 5 row counts, or 41,943,040 individual comparisons per run. One slot varies at a time. The other inputs are zero. The fragment includes mask restoration and the per-half tests, ending before subsequent reductions. Rows 0 and 8 exercise counts 0, 1, 8, 9 and 16. Mask 0 selects no slot, 1 the selected slot, 2 its neighbor and 3 all other slots. The host checked each flag and the Python reference verified all 640 groups using IEEE half conversion. There were 786,336 flags and zero disagreements. This is exhaustive over the one-slot grid only.
* **Deliberate error.** Using the first row’s mask for the second in the unrolled loop trips the test at nine rows, mask 1, slot 6, input 0x0000. The overwritten zero becomes an intentional negative infinity. The broken check rejects it. Both compilers caught this on the same input.

RTX 3050 Laptop, sm_86, NVCC 12.8.93 and 13.0.88, two complete runs per compiler. Both full CSVs matched across all four runs. These tests use synthetic arrays. Hopper WGMMA execution, application accuracy and timing are outside this test.

## Repeat

Keep the adjacent finite-shift and finite-recheck directories. Select one toolkit on PATH and set REPO to a local CUDA Git checkout containing commits 015fd075, cae1663d, df892196 and 0ecefc84. Use Python 3.10 or newer. Include the matching toolkit library directory if using split packages.

~~~bash
set -eu
d=$(mktemp -d)
python3 -IB emit.py "$REPO" > "$d/replay.cu"
python3 -IB emit.py "$REPO" bits > "$d/bits.cu"
for u in replay bits; do
  nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 "$d/$u.cu" -o "$d/$u"
done
for i in 0 1; do
  "$d/bits" > "$d/bits-$i.csv"
  python3 -IB check.py "$d/bits-$i.csv"
  cmp bits.csv "$d/bits-$i.csv"
  "$d/replay" > "$d/replay-$i.csv"
  python3 -IB ../finite-recheck/check.py "$d/replay-$i.csv" > "$d/summary"
  cmp ../finite-recheck/results.txt "$d/summary"
done
cmp "$d/replay-0.csv" "$d/replay-1.csv"
sed 's/n8 + 2)) \& 3u/n8 + 0)) \& 3u/' "$d/bits.cu" > "$d/broken.cu"
nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 "$d/broken.cu" -o "$d/broken"
rc=0
"$d/broken" > "$d/bad.csv" 2> "$d/bad.err" || rc=$?
test "$rc" = 1
grep -F 'rows=9 variant=1 slot=6 bits=0000 expected=0 observed=1' "$d/bad.err"
~~~

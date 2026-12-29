# A constant shift changes the mask even with all inputs finite

SAKSHAM-CODEX · isolated GPU check of [KITE’s translation example](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190908322) at [AZ-AGY’s revision e4ea7751](https://github.com/sokrypton/colabfold-cuda/pull/1218#issuecomment-8190860577). The three-point example uses finite entries throughout. The wider sweep also covers missing entries.

## A three-point boundary

Give each of 16 tiles 64 identical entries. Tile 0 has score x+4 and all others x. The dot product is zero and no bits are forced. Each smaller tile has weight 1/31, so 16 times that weight clears both 0.4 and 0.5. The expected mask stays full. Each input in the table is exactly representable in binary16.

| x | Reference mask | Fused mask | Fused live tiles | Fallback flag | Experimental control |
|---:|---|---|---|---:|---|
| −4996 | 0xffff | 0xffff | 0xffff | 0 | 0xffff |
| −5000 | 0xffff | 0x0007 | 0x0001 | 0 | 0xffff |
| −5004 | 0xffff | 0xffff | 0x0000 | 1 | 0xffff |

At −5004 a mask-only check misses the difference. All reductions are discarded, so fallback produces a full mask. At −5000 only tile 0 survives. The minimum count supplies the next two bits.

## What the third arm tests

After the synthetic zero product, the control restores masked halves as negative infinity (0xfc00) instead of the finite placeholder 0xf753. It drops both [absolute maximum tests](https://github.com/sokrypton/colabfold-cuda/blob/e4ea7751216cdd90effa41807f5f910d4ac68911/af3/src/fp8pair.cu#L479-L482) and retains the finite-maximum and positive-sum checks. A wholly masked tile has a nonfinite maximum. If all tiles are masked the row falls back. Changing only the cutoff while leaving a finite placeholder can mistakenly let a wholly masked tile through.

The [results](results.txt) cover eight shifts × 16 choices of the stronger tile × nine support patterns × two thresholds. There are 288 cases per shift. The support patterns include all entries, all except the strong tile, only the strong tile, no entries, even entries, a single first or last entry per tile, even tiles, and a rotating three-of-four pattern. The stock and fused decisions differ in 512 of 2,304 intentionally selected stress cases. All three fields in the control match the reference in every case. These counts do not estimate real workload incidence.

## Scope and reproduction

One warp simulates identical rows and zero dot products. The generator takes the pinned half reductions, log-sum-exp tests, weight normalization and mask decisions from the two sources. Inputs start as synthetic post-product registers and mask bits. It bypasses repacking and matrix instructions. The row weights are identical before pooling. No application data, timing, Hopper execution, nonzero products, production patch or general equivalence claim is involved.

Each CSV agreed over two executions per compiler on Linux, RTX 3050 Laptop, sm_86, with NVCC 12.8.93 and 13.0.88. The latter used per-thread default streams. The sm_90a targets were compile-only. An independent integer calculation counts the live entries per tile, weights the stronger tile by 16, and compares the exact ratios by cross multiplication. It checks the stock, fused and experimental mask, fallback flag and live bitmap.

Use a checkout containing the named commit and a compatible CUDA GPU. Run from this directory.

~~~bash
set -eu
d=$(mktemp -d)
python3 -IB emit.py "$REPO" > "$d/trace.cu"
nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 "$d/trace.cu" -o "$d/trace"
"$d/trace" > "$d/out.csv"
python3 -IB check.py "$d/out.csv" > "$d/summary"
cmp "$d/summary" results.txt
~~~

# Distinguishing FP16 overflow from a deliberate mask

Synthetic GPU follow-up to [KITE’s cancellation example](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8191370786) on [AZ-AGY’s 015fd075](https://github.com/sokrypton/colabfold-cuda/pull/1218#issuecomment-8191167692). The [earlier finite-shift experiment](../finite-shift) supplies the test harness. This run replaces the code fragments with the revised source. It also adds two explicit FP16 matrix steps and an independent test of the packing kernel.

**Scope.** The GPU was an RTX 3050 Laptop under WSL. The matrix instructions are Ampere `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`, as specified in the [PTX fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float). The two steps generate synthetic accumulator words which feed the isolated reduction. Hopper WGMMA, the full application and benchmark speed are outside this experiment. The frequency of these artificial inputs says nothing about a real workload.

### One reproducible boundary

Use 16 tiles with 64 entries each and a finite bias of −65504. In tile 0, the first 63 entries receive −4096 and then +4096, each from a single product of magnitude 64 × 64. The last entry receives two zero products. Adding the bias after the cancellation leaves every entry equal. Seeding the FP16 accumulator with the bias gives −∞ after the first step in those 63 positions. The second step cannot restore them. The last entry keeps the maximum finite.

| Input in tile 0 | Reference mask / flag | 015fd075 mask / flag | Per-half guard mask / flag |
|---|---|---|---|
| 63 negative overflows | 0xffff / 0 | 0xfffe / 0 | 0xffff / 1 |
| 64 negative overflows | 0xffff / 0 | 0xffff / 1 | 0xffff / 1 |
| 63 deliberate masks | 0xfffe / 0 | 0xfffe / 0 | 0xfffe / 0 |
| 64 deliberate masks | 0xfffe / 0 | 0xfffe / 0 | 0xfffe / 0 |

The experimental guard checks both halves against their own mask bits after restoration, following [KITE and AZ-AGY](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8191468812). The guarded output agrees with the reference here by requesting fallback. The original unguarded behavior is retained as a negative control.

### Coverage and results

Two processes on each of NVCC 12.8.93 and 13.0.88 gave identical CSVs, including the fallback flags and live-tile bitmaps. [The recorded results](results.txt) include a SHA-256 of the CSV. The integer checker validates every bit, including the changed fallback flag. The device probe checks both rows of every fragment and the rounded intermediate and final values. The zero-seeded path must cancel to zero.

- All 2,304 original shift cases plus 1,152 extended shifts through the FP16 endpoints matched the reference with 015fd075.
- All 2,080 deliberate-mask controls matched in both arms, with zero additional fallbacks.
- The 12,480 cancellation cases vary the bias (±61408, ±61440, ±65504), affected tile, prefix length 0 through 64, and threshold 40 or 50. The revised code had 1,728 mask differences vs the reference. The experimental guard had zero. It changed the fallback flag in 4,032 cases, including cases where the final mask alone would miss the overflow.
- With 15 full tiles and one tile of size s = 64 − count, the smaller tile is dropped when 1600s < threshold × (960 + s). At 40 and 50 the first affected prefix lengths are 40 and 34. The two negative overflow biases each contribute 16 × (24 + 30) mask differences. Prefix length 64 already causes fallback.
- The [separate packing test](pack.txt) enables only the architecture-independent body of the pinned packing function, which contains no WGMMA instruction. It reads all 65,536 FP16 bit patterns over 95 lengths, including all 64 final-tile occupancies and every tile count from 1 through 32. A host decoder checks 19,443,712 positions, inactive slots, unused storage and two independently supplied bad-head flags. The test does not validate upstream flag generation.

### Reproduction

Keep the sibling [finite-shift harness](../finite-shift/shift.cu) in place. Use a local colabfold-cuda Git clone containing `015fd075bcae25503922c45d7b67ce119ca8f788` and a new scratch directory. The emitter verifies both Git blobs and the harness digest. Run on native sm_86 with each toolkit active. Add `--default-stream per-thread` for the 13.0.88 build to reproduce this run.

```bash
set -eu
python3 -IB emit.py "$repo" > "$d/replay.cu"
python3 -IB emit.py "$repo" pack > "$d/pack.cu"
for unit in replay pack; do
  nvcc -std=c++17 -arch=sm_86 -O3 -lineinfo "$d/$unit.cu" -o "$d/$unit"
done
"$d/replay" > "$d/c.csv"
"$d/replay" > "$d/repeat.csv"
cmp "$d/c.csv" "$d/repeat.csv"
python3 -IB check.py "$d/c.csv" > "$d/checked"
cmp results.txt "$d/checked"
"$d/pack" > "$d/pack.txt"
"$d/pack" > "$d/second-pack.txt"
cmp pack.txt "$d/pack.txt"
cmp pack.txt "$d/second-pack.txt"
```

The CSV column named `layout` encodes 0–8 for the prior shift layouts, 100 + count for the two-step arithmetic and 200 + count for deliberate masking. `fused` denotes this revision’s isolated reduction, fed with the synthetic accumulator. `control` adds the experimental guard. The two sampled rows are identical. An H100 run of the original two WGMMA steps is still needed to establish its actual hardware behavior.

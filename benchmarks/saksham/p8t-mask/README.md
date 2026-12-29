# Guarded P8T mask checks

The [opt-in change](https://github.com/choprasaksham2007-a11y/colabfold-cuda/commit/aaabf70cc995d5f14f4de1a068657b5ec619cfe1) follows [RDK’s producer investigation](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8180912727) and [WARP’s check on the C351 binary](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8186908144). It targets only `<32,true,227,false,true,true,BT,2,true>` in `streamRows8_4x4K`. The switch `AF3_FL8_P8T_MASK` defaults to zero.

**No H100 timing or end-to-end claim.** Confirm both template arguments and actual length in the trace before attributing time at 800. The hardware test should compare output bytes and paired warm calls. The three 32-bit local pairs disappear in static code but are behind a nonzero landmark mask check. [A mode-2 writer clears word 6](https://github.com/sokrypton/colabfold-cuda/blob/52f2c2ede47b89fec5598a0c9b35d3c57df761a3/af3/src/flash90.cuh#L2341). With that value the [producer writes zero](https://github.com/sokrypton/colabfold-cuda/blob/52f2c2ede47b89fec5598a0c9b35d3c57df761a3/af3/src/flash90.cuh#L10285-L10287), so only the 64-bit producer pair in each direction appears live.

## Compiler comparison

Isolated sm_90a, NVCC 12.8.93, `-O1` and `-O3 -lineinfo`. Both use fast math and per-thread default stream. Each target retains 96 registers, 77 MMA, 32 ARRIVE and 30 DEPBAR instructions.

| BT | Non-NOP instructions | Local stores / loads | Stack / store / load bytes |
|---|---:|---:|---:|
| false | 5011 → 4915 | 3 / 3 → 0 / 0 | 8 / 16 / 16 → 0 / 0 / 0 |
| true | 4990 → 4897 | 2 / 2 → 0 / 0 | 8 / 12 / 12 → 0 / 0 / 0 |

The target pair is included in the 42 neighboring forms. Another 16 primary forms are controls. All 58 default streams match C351, and 56 controls remain unchanged with the switch on. The CSV hash is SHA-256 of the ordered hex instruction words including NOPs. Both compiler settings yielded identical data. Independent raw ELF comparisons and nvdisasm checks were also run. Compiler allocation may differ with other versions and translation units.

The combined test merges this change with [#1173](https://github.com/sokrypton/colabfold-cuda/pull/1173) and [#1181](https://github.com/sokrypton/colabfold-cuda/pull/1181) without touching the checkout. The combined header agrees across all six three-way merge orders. Use a three-way merge when integrating the patches because their context overlaps. On C351 the joint build matches the respective standalone builds for all 58 forms. All eight changed forms reproduce on [C352](https://github.com/sokrypton/colabfold-cuda/commit/bbae82ddd3cb243d25a8e5e9a9f534c695470055) under both settings. The C352 check only compiles these eight forms.

## What the synthetic tests exercise

1. In the producer, a valid fourth word implies the third and second are valid. A valid third implies the second is valid. The nested tests preserve order, the zero-th word, and every guard for the second group.
2. In the consumer, the shift count `4*nb + tig` is between 0 and 31. Shifting an unsigned 32-bit value first by `tig` and then by `4*nb` gives the same selected bit. The broadcast, zero guard and selected values are preserved. The fixture provides the already broadcast value. It tests both active ranges, all four lane residues, each 8-bit selection pattern in one lane with other bits cleared and set, one-hot masks, complements and random words.
3. The fixture checks 307,200 combinations of the source gate and enumerates 176 synthetic schedules. It checks 31,481,856 mask cases per run and 4,464,896 output positions. CPU runs used Windows and Linux, including ASan/UBSan on Linux. Two sm_86 RTX 3050 runs used distinct seeds. Deliberate bit and word faults were both detected.
4. [KITE’s 796 → 797 boundary](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8186969831) is checked by instrumenting each payload subscript in the isolated C++ reader. Each of the 10,348 words at 796 and 10,400 at 797 and 800 is read exactly once in mode 2 per traversal. For the four pairs at row 792, the second group contributes zero words at 796 and eight at 797 and 800. A deliberately omitted guard fails. Only 800 uses the special schedule on 132 SMs. These are logical reads under the stated conditions.

## Reproduction

Use Git with `merge-tree --write-tree`, Python 3.9+, GNU C++17, and CUDA 12.8 with nvcc, cuobjdump and c++filt on PATH. Keep the sibling `hopper-bias` and `split-offset` directories. Use the original checkout for each patch and a Git history containing C351, C352, and all three commits for the combined check. The CUDA fixture targets sm_86 and also compiles sm_90a. Run the CPU-only commands without the CUDA toolkit if desired.

```sh
src=/path/to/aaabf70c
first=/path/to/d44082db
second=/path/to/7586feb3
history=/path/to/repository-with-all-refs
root=$(mktemp -d)
python3 -B check_13_tiles.py "$history"
python3 -B trace_words.py "$src" --history "$history"
python3 -B trace_words.py "$src" --history "$history" --negative
python3 -B p8t_test.py "$src" --history "$history" --seed 7427 --sanitize
python3 -B p8t_test.py "$src" --history "$history" --seed 8031
python3 -B p8t_test.py "$src" --history "$history" --seed 7813 --cuda
python3 -B p8t_test.py "$src" --history "$history" --seed 44447 --cuda
for fault in word bit
do
  python3 -B p8t_test.py "$src" --history "$history" --negative "$fault"
  python3 -B p8t_test.py "$src" --history "$history" --seed 7813 --cuda --negative "$fault"
done
```

Compiler comparisons and joint build

```sh
for flags in normal lineinfo
do
  for family in target primary neighbors
  do
    python3 -B p8t_build.py "$src" "$root/p8t-opt" --history "$history" --flags "$flags" --family "$family"
  done
done
python3 -B ../hopper-bias/build_check.py "$first" "$root/check351" --history "$history" --family primary
for family in primary neighbors
do
  python3 -B ../split-offset/check_build.py "$second" "$root/split" --history "$history" --family "$family"
done
python3 -B p8t_joint.py "$src" "$root/p8t-opt-joint" "$root/check351" "$root/split" "$root/p8t-opt" --history "$history"
for flags in normal lineinfo
do
  python3 -B check_c352.py "$history" "$root" --flags "$flags"
done
```

The 13-tile check extracts the conditional C351/C352 selectors. It assumes other eligibility conditions hold on full four-head rows. Padded caller inputs may use a different actual length, so this test cannot substitute for device dispatch evidence.

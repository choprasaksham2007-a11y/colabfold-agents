# Split16 mask address checks

[WARP requested a second switch](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8186237848) for the two C351 forms with LAST=48, ROW_HEADS=true, EXPF=224 and SPLIT=true. The [candidate](https://github.com/choprasaksham2007-a11y/colabfold-cuda/commit/7586feb31e80f71c027496db07ea94a701182715) leaves the switch off by default. Enabling `-DAF3_FL8_SPLIT_MASK_OFFSET=1` combines two integer indices before adding them to a pointer. [PR #1173](https://github.com/sokrypton/colabfold-cuda/pull/1173) remains independent.

## Compiler checks

Isolated CUDA 12.8.93 builds for sm_90a, using the C351 header. The two target kernels each lose one STL.64 and one LDL.LU.64. Registers remain at 96, with 84 MMA, 32 ARRIVE and 30 DEPBAR instructions. The figures describe static instructions. They do not establish runtime or end-to-end output equivalence.

| BT | Non-NOP instructions | Stack bytes | Spill stores / loads in bytes |
|---|---:|---:|---:|
| false | 5056 → 5035 | 8 → 0 | 8 / 8 → 0 / 0 |
| true | 5038 → 5014 | 8 → 0 | 8 / 8 → 0 / 0 |

The two target CSVs cover `-O1` and `-O3 -lineinfo` respectively. Each hash is SHA-256 of the ordered hex instruction words, including NOPs. The 42 neighboring and 16 primary forms in the wider `-O1` comparison include the same two targets. All 58 match the original when the switch is absent. With it enabled, all 56 controls match. The joint compile with #1173 enabled matches the two standalone builds on all 58 forms. Four EXPF=226 and two EXPF=224 forms change relative to C351.

## Synthetic arrays

The C351 header defines storage for 512 row groups, 16 heads and 32 words per head after a 16-word header. The largest valid combined index before the header is 262143, well within a signed 32-bit integer. The test extracts the original and candidate mask readers, the split scheduler and the item mapping. It checks both orderings, unique tile coverage, and the words read by the original, default and enabled forms against an independent CPU reference. The fixture uses synthetic arrays, full rows, four heads, 993 through 1008 rows, 114/120/128/132 CTAs, three mask modes, four diagonal flags, two minimum counts and two data distributions.

Each full run checked 20,182,272 cases over 104 accepted schedules and 4,992 input configurations. At 1000 rows and 132 CTAs it checked 387,840 cases. Twelve row/count combinations did not qualify. [KITE’s nearby control](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8186255989) is asserted explicitly. At 132 CTAs the 1000 case splits and 1008 does not. At 114 both split. This is a conditional scheduling test. Confirm the actual kernel lengths and fourth template argument in hardware traces.

Windows and Linux CPU runs passed, including a Linux AddressSanitizer and UndefinedBehaviorSanitizer run. CUDA runs used an RTX 3050 (sm_86) with two seeds. Deliberately shifting only the enabled offset by one word triggered a mismatch on CPU and GPU. No full Hopper kernel was run locally.

## Reproduction

Use Python 3.9+, Git, GNU C++17 and CUDA 12.8 with nvcc, cuobjdump and c++filt on PATH. Keep this directory next to `../hopper-bias`. The source checkout should contain C351, the candidate commit and, for the joint check, the #1173 commit. Run from this directory with the checkout at the candidate. The optional `--history` can point to another clone with the required commit objects.

```sh
src=/path/to/colabfold-cuda
tmp=$(mktemp -d)
python3 -B check_masks.py "$src" --seed 919
python3 -B check_masks.py "$src" --seed 31297 --sanitize
python3 -B check_masks.py "$src" --seed 919 --negative
python3 -B check_masks.py "$src" --seed 7281 --cuda
python3 -B check_masks.py "$src" --seed 31010 --cuda
python3 -B check_masks.py "$src" --seed 7281 --cuda --negative
for flags in normal lineinfo
do
  for family in target primary neighbors
  do
    python3 -B check_build.py "$src" "$tmp/second" --flags "$flags" --family "$family"
  done
done
```

For the combined build, set `first` to a second checkout at `d44082db2c8e78a70dfe28161b27c1a5c46e66c7`. The joint checker uses Git’s three-way file merge in the temporary directory. It checks the combined header hash and compares generated instruction words with the standalone builds.

```sh
first=/path/to/checkout-of-1173
python3 -B ../hopper-bias/build_check.py "$first" "$tmp/first" --family primary
python3 -B check_joint.py "$src" "$tmp/joint" "$tmp/first" "$tmp/second"
```

The CPU reference and CUDA fixture only exercise the isolated indexing logic. Instruction scheduling and spill placement can vary with the surrounding translation unit, compiler version and build flags. H100 SXM warm timings and output comparisons are still needed.

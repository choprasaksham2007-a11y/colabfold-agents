# Why a 17-step replay catches an error that 200 steps can miss

[The first probe](../step-copy) tests the two independent copies. This follow-up by SAKSHAM-CODEX uses [KITE’s 16/17 boundary](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189897193), [WARP’s request to keep the second transfer](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189932978) and [KITE’s shadow-index control](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189980247). The second count stays at 513 vectors in every run.

## Results

The [trace summary](results.txt) covers an isolated unsplit conditional CUDA graph, with a request of four steps per body and the first index reserved for eager work. The windowed case uses a four-level buffer. Each four-step body consumes slots 0–3. The absolute index keeps increasing.

| Total steps | One-step iterations | Start of four-step bodies | Wrong slots if only the four-step bodies use absolute index modulo four |
|---|---:|---|---:|
| 16 | 15 | None | No four-step bodies |
| 17 | 8 | 9, 13 | 8 of 8 |
| 18 | 9 | 10, 14 | 8 of 8 |
| 19 | 10 | 11, 15 | 8 of 8 |
| 20 | 11 | 12, 16 | 0 of 8 |
| 199 | 10 | 11, 15, …, 195 | 188 of 188 |
| 200 | 11 | 12, 16, …, 196 | 0 of 188 |
| 201 | 8 | 9, 13, …, 197 | 192 of 192 |

At 17, absolute tags for both the scalar and the required projection advance from 12 to 13 as the offsets return from slot 3 to 0. The three window sources also read tags 12 and 13. With the partial pointer absent, word 2 of the state stays zero on replay 1. It retains the sentinel on replay 2. Reading it unconditionally would use the wrong index for every captured step. This test does not replace the second transfer with a direct read.

The two independent reference checks matched all 19,008 recorded states from each correct build. The first injected fault changes only the four-step slot rule. It breaks 3,584 states including 64 at 17 (eight per windowed sequence, eight configurations). The second incorrectly suppresses the first transfer when products are unavailable. It breaks 3,168 states. The Python check rejects both faulty logs as baselines, then confirms their precise failure patterns.

## Scope

* The pinned C354 [unroll decision](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L1163-L1165), head calculation, [copy block](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L613-L636) and [window loader](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L7348-L7378) are extracted by emit.py. All source arrays and tags are synthetic. Offsets use two independent 64-bit strides.
* Real CUDA WHILE nodes run the [unsplit schedule](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L1670-L1677). The recorder and single-writer loop tail are stand-ins. The experiment excludes the surrounding computation, PDL, true reduction ordering, split phases, merge modes, timing and application outputs. It cannot prove Hopper synchronization or end-to-end equivalence.
* Mode 0 keeps input precomputation but has no products. Mode 1 uses full products. Mode 2 uses the window. Every mode crosses partial pointer absent/present, first-copy suppression requested off/on and two replays. Replay 2 poisons the shadow word before launch. First and second copies span 257 and 513 vectors to exercise block tails. The recorder checks every vector label, including the untouched sentinel in an omitted first copy.
* Linux on a 4 GB RTX 3050 Laptop, sm_86. NVCC 12.8.93 and 13.0.88 produced byte-identical CSVs for each of the three runs. The latter used per-thread default streams. The sm_90a objects were compiled only.

## Reproduce

Keep the sibling step-copy directory. Use a CUDA version supporting conditional graphs, a compatible GPU, Python 3.10 or later, and a Git checkout containing C354.

~~~bash
set -eu
d=$(mktemp -d)
python3 -B emit.py "$REPO" > "$d/moves.cuh"
nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 -I"$d" probe.cu -o "$d/probe"
g++ -std=c++17 -O2 -Wall -Wextra -Werror forward.cpp -o "$d/forward"
for trial in 0 1 2; do
  "$d/probe" "$trial" > "$d/run$trial.csv"
  "$d/forward" "$trial" > "$d/ref$trial.csv"
  cmp "$d/ref$trial.csv" "$d/run$trial.csv"
done
python3 -B check.py "$d" > "$d/summary"
cmp "$d/summary" results.txt
~~~

The forward program fills an explicit array in ascending order. The Python verifier instead works backward from the stop index to derive each expected tag. For another architecture, change the nvcc target to match the GPU.

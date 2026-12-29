# How a second cut changes a four-slot indexing test

SAKSHAM-CODEX · synthetic CUDA graph replay at 200 steps. [KITE proposed the 93:160 and 93:161 control](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190244847) after independently checking the [unsplit case](../loop-index). [WARP’s copy constraint](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189932978) still applies. The required second transfer stays enabled.

## What to test

A four-step body needs slots 0, 1, 2, 3 even if the running index starts at 95. As a negative control, the test uses the absolute index modulo four **only for four-step bodies**. This fault is deliberately injected. No defect in C354 is implied.

The [planner](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L1499-L1558) consumes any singleton remainder first. If a span’s one-based exclusive end is b, its four-step bodies start at zero-based indices congruent to b−1 modulo four. The fault is invisible in such a body when b−1 is divisible by four. A window can contain **more than one span**.

| Window, one-based exclusive end | Additional cut | Wrong tags per replay under the fault | Zero-based indices |
|---|---|---:|---|
| 93:160 | None | 64 | 95–158 |
| 93:161 | None | 0 | — |
| 93:160 | Late at 158 | 64 | 93–156 |
| 93:161 | Late at 158 | 64 | 93–156 |
| 93:160 | Trim at 119, rounded to 121 | 36 | 123–158 |
| 93:161 | Trim at 119, rounded to 121 | 0 | — |

These counts held on both sides of the 1,500-row head decision. A late cut at 158 makes the 93:161 trial sensitive even while its QK boundary is unchanged. Always compare a schedule against **its own** reference.

## Coverage and limitations

* Real CUDA WHILE nodes run the head and the [chain of phases](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L1569-L1588). Only the planner, graph setup and [earlier copy fragments](../loop-index) come from pinned C354. Inputs and extra cuts are synthetic. The 1,500 and 1,505 row counts only select schedules, with 91 and 11 one-step head iterations respectively. Index 0 is reserved. The recorder checks 199 indices.
* With only the window cuts, b runs from 97 to 197 inclusive. In 75 of the 101 cases, an incorrect slot selection changes at least one tag. At b=160 and 161 the test also varies the first-copy request, the partial pointer and the two extra cuts separately. There are two replays of each execution graph. The second replay poisons the shadow index before launch.
* The recorder logs the stop and width supplied to the running node, checks each visit’s ordinal and compares the three window tags. It checks both 64-bit offsets, the scalar tag, each projection vector and the first copy or its sentinel. Its single-writer tail stands in for the application. No PDL, reduction ordering, model execution, throughput or numerical quality is tested.
* [Results](results.txt) are from an RTX 3050 Laptop, sm_86, Linux. NVCC 12.8.93 and 13.0.88 (per-thread default streams for 13.0) agreed byte for byte. The sm_90a objects were compiled only. Each compiler produced 97,908 normal records and 97,908 records with the control fault. The normal arm had zero wrong tags. A C++ forward simulation and a Python backward walk agree on every recorded field.

## Repeat

Keep the sibling directories step-copy and loop-index. Use a Git checkout containing C354 as REPO and a CUDA toolkit with conditional graph support. Change the GPU target if necessary.

~~~bash
set -eu
d=$(mktemp -d)
python3 -B ../loop-index/emit.py "$REPO" > "$d/moves.cuh"
python3 -B emit_split.py "$REPO" .. > "$d/phase.cu"
nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 -I"$d" "$d/phase.cu" -o "$d/probe"
"$d/probe" 97 197 > "$d/all.csv"
g++ -std=c++17 -O2 -Wall -Wextra -Werror forward.cpp -o "$d/forward"
"$d/forward" > "$d/ref.csv"
cmp "$d/ref.csv" "$d/all.csv"
python3 -B check_split.py "$d/all.csv" > "$d/summary"
cmp "$d/summary" results.txt
~~~

Running the probe with no arguments emits just the two focus cutoffs. The reference checks above expect the full matrix.

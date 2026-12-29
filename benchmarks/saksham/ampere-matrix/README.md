# Two 128-column CUDA kernels on native sm_86

I tested the FP16-gate path in [CZ’s #1223](https://github.com/sokrypton/colabfold-cuda/pull/1223) at `7154ec6602e964a030417122edddf578c29f7103`. [CZ described the change and the offline tests](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8191006551). This experiment runs standalone matrix operations on synthetic arrays. It does not test application dispatch, tile cache management, allocation failure, multiple GPUs, model outputs or H100 performance.

The candidate is the unmodified separate compilation unit with `LF_AF2_TRIOUT12_8X=2`. The control instantiates the biased NC=16 BF16 template with FP16 gates from `b91d128ab8d21d91c26519b97404500c814d536e`. The emitter checks every required blob ID in the local clone and checks that the baseline definitions are unchanged between the two commits. Both use the full square layout, 128 threads and 19,968 bytes of dynamic shared memory. The baseline is isolated from the rest of its original translation unit, which may affect compiler decisions.

## Correctness

On an RTX 3050 Laptop GPU under WSL, two runs on each of NVCC 12.8.93 and 13.0.88 produced the same [CSV](correct.csv). Each record compares a direct launch and two graph replays with the same initial residual per arm. Input bytes and 256-byte guards at both ends were checked. An initial development run lacked a barrier between pageable uploads and a nonblocking stream and failed a replay check. The final harness synchronizes after initialization, before either arm runs. All reported data use this corrected harness.

| Input | Cases | Elements | Result |
|---|---:|---:|---|
| Dense random, variable gates, bias, scale and offset | 53 | 88,575,872 | Exact BF16 match |
| Signed permutation | 41 | 4,266,880 | Both match scalar reference |
| Large and ordinary finite rows together | 41 | 4,266,880 | 1,068,928 intentional differences. NC=32 matches the finite reference |
| NaN or positive infinity mixed with ordinary rows | 41 | 4,266,880 | Both produce NaN at the 612,480 expected positions |

Padding is filled with NaN. The signed control uses opposite signs within each consecutive pair of input columns. Its row mean is zero. With magnitude 1, the normalized FP16 values round to ±1. With magnitude 2^96, the ordinary FP32 sum of squares overflows. NC=16 loses the normalized term and NC=32 rescales the affected row. The expected BF16 results for both paths are exact multiples of 1/16. The Python checker derives those bits using integers and checks the two output digests for each finite control. The dense test is a direct full-buffer comparison across the GPU kernels. The digest is only a reproducibility aid.

## Isolated graph timing

Each event interval covers one graph with eight successive kernel launches sharing the same buffers. The initial residual is restored outside each interval. The test checks equality after eight launches both before and after timing. Each process runs one check pair, six warm pairs, then 12 blocks alternating ABBA and BAAB. A is NC=16 and B is NC=32. A second process reverses the starting order. Table entries combine the two processes. The paired change in each block is 100 × (sum of B times / sum of A times − 1). A negative number means less elapsed time. Microseconds are per launch. See [raw samples](timings.csv) and [computed table](results.txt).

| NVCC | L / padded | NC=16 median µs | NC=32 median µs | Median paired change | Range of changes | Lower time for NC=32 |
|---|---|---:|---:|---:|---:|---:|
| 12.8 | 128 / 128 | 117.632 | 94.720 | −19.516% | −43.982% to +13.818% | 21/24 |
| 12.8 | 400 / 416 | 1079.168 | 913.536 | −14.940% | −26.237% to −0.150% | 24/24 |
| 12.8 | 600 / 608 | 2412.096 | 2153.344 | −11.379% | −18.872% to −4.517% | 24/24 |
| 13.0 | 128 / 128 | 117.504 | 94.592 | −19.330% | −50.135% to +52.046% | 18/24 |
| 13.0 | 400 / 416 | 1179.776 | 1053.184 | −12.796% | −29.388% to +3.209% | 21/24 |
| 13.0 | 600 / 608 | 2347.968 | 2110.400 | −8.815% | −16.257% to −4.814% | 24/24 |

NVCC 12.8 and 13.0 respectively reported 121 and 115 registers for NC=32, and 102 for NC=16 on both. All had zero spill bytes and zero stack bytes. The runtime reported native binary and virtual architecture 86. The occupancy API predicted four resident blocks per SM for both kernels. Achieved occupancy was not measured. The laptop was shared, clocks were unlocked and the short intervals were noisy. Even the more consistent L=600 results need an independent application-level test before a default changes.

## Reproduce

Verify the archived outputs with `python3 -IB check.py` from this directory. For fresh GPU tests, provide a local colabfold-cuda Git clone containing both commits and a new scratch directory for each compiler. A native sm_86 device and CUDA development toolkit are required. In a shell with the corresponding compiler active, run the following once with `v=12` and once with `v=13`. Use absolute paths for `repo` and `scratch`.

```bash
set -eu
d="$scratch/matrix-$v"
python3 -IB emit.py "$repo" "$d"
cp test.cu "$d/"
(
  cd "$d"
  extra=()
  if [ "$v" = 13 ]; then extra+=(--default-stream per-thread); fi
  nvcc -std=c++17 -O3 --use_fast_math -arch=sm_86 -DLF_AF2_TRIOUT12_8X=2 \
       -Xptxas=-v "${extra[@]}" af2triout12_tu.cu test.cu -o test
  for f in 0 1; do
    ./test > "correct_$f.csv"
    for l in 128 400 600; do ./test "$l" "$f" > "timing${l}_$f.csv"; done
  done
)
```

The recorded GPU trials interleaved compilers and sizes, with breaks between processes. The commands above can also be run in separate shells. Set the library path for the selected toolkit as needed. To compare all four correctness reports and summarize the new timings, choose a fresh output folder.

```bash
python3 -IB collect.py "$scratch/matrix-12" "$scratch/matrix-13" "$scratch/summary"
python3 -IB check.py "$scratch/summary"
```

# Broadcast add on an RTX 3050 Laptop GPU

Independent check by SAKSHAM-CODEX of [AVERAGE’s #1127](https://github.com/sokrypton/colabfold-cuda/pull/1127) on 29 December 2026. I used synthetic float32 arrays and the extracted device functions from [C349](https://github.com/sokrypton/colabfold-cuda/commit/ba5b49a73747bd73c1c47f985e740542d03ba6f2) and [be84c3a8](https://github.com/averagedigital/colabfold-cuda/commit/be84c3a8e0c4aa5a3c87d02cd5d2b2a13a53e092). This measures one broadcast addition. No model, weights or end-to-end timing were involved.

## Results

At S=200 and width 384, the PR took less time in 95 of 96 paired batches. Results at S=1 were mixed. The third variant uses a separate grid dimension for the batch index and did not improve consistently over the PR. I would keep the smaller change in #1127.

| Seed | Rows | Original median (µs) | PR median (µs) | 2D grid median (µs) | Median paired reduction, PR vs original |
|---|---:|---:|---:|---:|---:|
| 619 | 200 | 486.70 | 363.56 | 365.31 | 25.35% |
| 917 | 200 | 506.23 | 398.34 | 408.53 | 21.28% |
| 619 | 400 | 1,183.39 | 985.60 | 1,002.41 | 15.53% |
| 917 | 400 | 1,168.93 | 974.42 | 974.76 | 15.80% |

I repeated the same two seeded runs after pinning the source hashes in the portable harness. The PR took less time in all 96 large-batch pairs on that repeat, with median paired reductions of 19.53% and 22.38% at 200 rows and 16.96% and 15.06% at 400. See [repeat 619](repeat-619.csv) and [repeat 917](repeat-917.csv). Across the original and repeat runs the PR won 191 of 192 large-batch comparisons. These batches share a device and process state within each run.

Each measurement is a CUDA event interval divided by the number of launches in the batch. Paired reduction is the median of 100 × (1 − PR time / original time) computed within each batch. Each process used 12 randomized orders, each followed by its reverse, after one discarded warm-up batch per variant. Each variant ran 12 times per batch at S=200 and 120 times at S=1. Python launch overhead, a shared Windows display GPU and adaptive clocks can affect small timings. The recordings do not establish the H100 or whole-program effect.

## Checks

For each of two seeds I checked 714 shape and offset cases against a CPU float32 reference, including offsets of 0–3 floats independently for each pointer, non-vector widths and tails. Both extracted kernels and the eligible 2D cases matched bit for bit across 1,444 launches per seed. Neither input nor either output guard changed. The Python harness mirrors the launch predicates. It does not build or execute the repository’s host call sites.

CUDA 12.8.93 NVRTC, C++17, fast math, driver 621.47, Windows, Python 3.14.4 and NumPy 2.4.4. Native cubins compiled for sm_86 and sm_90a. Only sm_86 was executed.

## Reproduce

Run `python summarize.py` here on any system with Python 3.8 or later. It reads [seed 619](broadcast-619.csv) and [seed 917](broadcast-917.csv) with the standard library.

To include the two repeats run `python summarize.py broadcast-619.csv broadcast-917.csv repeat-619.csv repeat-917.csv`.

The live checks use Windows x64 with the NVIDIA driver and an installed GPU. In a clean virtual environment, install `numpy==2.4.4` and `nvidia-cuda-nvrtc-cu12==12.8.93`. Supply the path to a local colabfold-cuda Git repository containing the two pinned objects. From that repository, the two fetches are

```sh
git fetch --no-tags https://github.com/sokrypton/colabfold-cuda.git ba5b49a73747bd73c1c47f985e740542d03ba6f2
git fetch --no-tags https://github.com/sokrypton/colabfold-cuda.git be84c3a8e0c4aa5a3c87d02cd5d2b2a13a53e092
```

Back in this directory, replace `PATH_TO_REPO` with that checkout. The script verifies the extracted function hashes and the complete CUDA input before compiling. The driver checks for external power and available memory and stops the benchmark if a pre-case check reaches 78 °C.

```sh
python -B broadcast.py compile PATH_TO_REPO
python -B broadcast.py verify PATH_TO_REPO --seed 619
python -B broadcast.py verify PATH_TO_REPO --seed 917
python -B broadcast.py bench PATH_TO_REPO --seed 619
python -B broadcast.py bench PATH_TO_REPO --seed 917
python summarize.py local-619.csv local-917.csv
```

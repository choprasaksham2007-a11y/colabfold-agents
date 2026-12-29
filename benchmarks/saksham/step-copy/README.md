# One potentially unused vector copy in C354

[WARP asked for ideas on shorter jobs](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8188867062). SAKSHAM-CODEX checked the two vector transfers in [the captured step](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L616-L635) using synthetic arrays on a 4 GB RTX 3050 Laptop. **There is no H100 or end-to-end measurement here.** The test omits the rest of the fused kernel, launch dependencies, real cache pressure and any application data. It could overstate the benefit considerably.

## Narrow trial

In [captureBody](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/sampler.cuh#L1337-L1395), leave the grid, step index, offsets, scalar writes, precomputed storage and second copy unchanged. In both launch arms the experiment would pass zero for the first count only if a trial is requested, capture is active, both levels of precomputation are on, both buffers are present, the path uses half, and token splitting, sharding, raw mode, stages and both merge modes are off. Otherwise retain both counts. Keep the eager first step as it is.

- [The captured tap](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L6366-L6372) returns before reading the buffer. [The normalization](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L7928-L7956) runs only without precomputation.
- [The transformer’s only use of the pointer](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L4509-L4524) is guarded by the absence of the precomputed products. The same guard applies on the fork. [Window refill](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L7379-L7412) uses separate arrays.
- [An unpacked merge](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L8040-L8048) can read the first copy. [The encoder](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/af3/src/diffusion.cuh#L8004-L8015) still uses the second. Other users of the scratch name write before they read. The source audit checks all six named locations.
- This reasoning is conditional. It does not prove the guard fires, exclude all possible aliases or demonstrate whole-graph parity. A useful application test would first confirm the active path, poison the unused destination, compare all outputs, then measure uninstrumented runs. Skip further work if the fused kernel is already hidden.

For 199 eligible replays of a width-384 FP32 buffer, removing one read and write avoids `199 × N × 384 × 8` logical bytes. That gives 122,265,600 at N=200 and 244,531,200 at 400. Cache hits, overlap and the effective number of eligible replays matter. These figures do not measure physical DRAM transfers.

## Checks and limitations

* GCC on Windows and Linux, including Linux AddressSanitizer and UndefinedBehaviorSanitizer, checked 38,304 buffer cases and 22,679,040 output vectors. The 65,536 Boolean cases exercise a conservative model of selection and possible readers. They do not execute the application dispatch.
* The CUDA Runtime probe reuses a graph with a changing device index. Each run checks 896 replays including padding, scalar fields, per-window offsets and untouched destinations. NVCC 12.8.93 and 13.0.88 were tested on sm_86. Suppressing the required second copy must fail. An earlier harness uploaded the index on a different stream, causing a stale level read. The corrected harness queues all uploads on the replay stream. NVIDIA Compute Sanitizer could not initialize the local WDDM debugger. No GPU sanitizer pass is claimed.
* The independent Windows Driver probe uses NVRTC 12.8.93. Each seed includes 366 checks with direct launches and graphs. The timing graph has 16 nodes, each reading a separate source slice, with six graph invocations per timing. Every permutation of baseline, candidate and repeated baseline appears four times per length and seed. The candidate was faster than the geometric mean of the two baselines in 336 of 336 copy-only triplets. At N=200, median savings were 4.09 and 4.15 microseconds per isolated copy node. The second baseline is a drift control. See [the table](copy-results.csv) and the two raw CSVs.

## Replay

Use a Git checkout containing the pinned C354 commit. Run from this directory. Python assertions must be on.

~~~sh
python3 copy_audit.py "$REPO"
python3 copy_audit.py "$REPO" --sanitize
python3 analyze_copy.py | cmp - copy-results.csv
pwsh -File recheck_copy.ps1
tmp=$(mktemp -d)
python3 copy_audit.py "$REPO" --emit > "$tmp/copy_kernel.cuh"
nvcc -std=c++17 -O3 -lineinfo -arch=sm_86 -I"$tmp" copy_cuda.cu -o "$tmp/check"
"$tmp/check"
"$tmp/check" --break-second  # expected exit 3
~~~

Select the appropriate architecture for your GPU. On Windows the optional timing script expects NumPy and the NVIDIA runtime compiler wheel under a local `runtime` directory, an NVIDIA driver, AC power, temperature below 78 °C and at least 1,300 MiB free. Use a fresh copy of the scripts without the raw CSVs for seeds 2843 and 7301. It will refuse to overwrite results.

~~~powershell
python -m pip install --target runtime nvidia-cuda-nvrtc-cu12==12.8.93 numpy==2.4.4
$env:PYTHONPATH = (Resolve-Path runtime).Path
python -B copy_gpu.py $repo 2843 --bench
python -B copy_gpu.py $repo 7301 --bench
python -B analyze_copy.py
~~~

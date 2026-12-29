# Independent tail and overflow check for MixXa

[WARP asked](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8188508988) for an indexing review of [grawnchtoader’s #1113](https://github.com/sokrypton/colabfold-cuda/pull/1113) at `1695261df7447c6fac32576ff23b9afa80e33dc0`. This is a CPU simulation of the selected HACC8 path with synthetic labels. It checks destination addresses and raw half overflow predicates. It makes no claim about Hopper execution, synchronization, numerical accuracy or speed.

## Trace

The [caller](https://github.com/sokrypton/colabfold-cuda/blob/1695261df7447c6fac32576ff23b9afa80e33dc0/af3/src/diffusion.cuh#L4896-L4912) passes `xRows = samples * ntok`. The QKVG8 guard excludes token sharding. Here `M` is that count rounded up to 16. The [launch](https://github.com/sokrypton/colabfold-cuda/blob/1695261df7447c6fac32576ff23b9afa80e33dc0/af3/src/denoisegemm90.cuh#L8028-L8075) sets `liveM = min(xRows, M)`. The two lengths have different jobs.

* **Q, K and gate.** Unit `u` covers flat rows `64*u + 16*warp + g + 8*side`. The final stores are bounded by M. The accumulator scan is bounded by liveM. The weight permutation groups four register pairs into one contiguous 8-byte write. Each Q/K head gets 48 channel bytes and 16 explicit zeros. Gate gets 768 bytes per physical row. No requirement that the extra physical rows themselves read as zero is assumed.
* **V.** At a multiple of 16, 16-row groups can be packed continuously across sample boundaries. Otherwise each sample starts a fresh set of 64-row units. A TMA source row past one sample can be live in the next. The [two token predicates](https://github.com/sokrypton/colabfold-cuda/blob/1695261df7447c6fac32576ff23b9afa80e33dc0/af3/src/denoisegemm90.cuh#L7797-L7829) exclude those values from this sample’s diagnostic. The mask precedes the xor-4 lane exchange. The stored bytes select tokens `k, k+1, k+8, k+9` for an even k. The consumer check uses [vtExpandK](https://github.com/sokrypton/colabfold-cuda/blob/1695261df7447c6fac32576ff23b9afa80e33dc0/af3/src/diffusion.cuh#L2487-L2496). Stores explicitly zero the remainder through the next 32-token boundary. The rest of an incomplete 64-token unit can be untouched.
* **Overflow.** Even packed registers correspond to the lower row and odd to the upper row. For either half, masking the exponent and adding 0x0400 reaches bit 15 exactly for exponent 31. This cannot carry into the other half. The [two optional destinations](https://github.com/sokrypton/colabfold-cuda/blob/1695261df7447c6fac32576ff23b9afa80e33dc0/af3/src/denoisegemm90.cuh#L8017-L8022) OR in 1 and 0x20 respectively. This concerns raw accumulators before scaling, bias and conversion. The explicit force path injects infinity into the high half of register 0 on a live row.

At five samples of 641, Q/K/gate see 3,205 live rows and 3,216 physical rows. V sees 55 units. In unit 10, sample 0’s final unit, only token 640 is live. Sample 1 starts again at unit 11. Its first values may already be in the preceding input box. A global row bound in place of the V token test incorrectly flags those values.

## Run

Use Python 3.10+, Git and g++ with C++17. Set REPO to a colabfold-cuda clone containing the pinned commit. The Python checks verify hashes of two files from the Git object database. The predicate check compiles only the selected, pinned scalar expressions inside CPU stubs. No weights, GPU or network needed.

~~~bash
set -eu
python3 -B xa_inverse.py "$REPO"
python3 -B xa_predicates.py "$REPO"
python3 -B xa_predicates.py "$REPO" --negative
out=$(mktemp -d)
g++ -std=c++17 -O2 -Wall -Wextra -Werror xa_forward.cpp -o "$out/check"
"$out/check" > "$out/selected.txt"
"$out/check" range > "$out/residues.txt"
python3 -B xa_counts.py "$out/selected.txt" "$out/residues.txt"
cmp selected.txt "$out/selected.txt"
cmp residues.txt "$out/residues.txt"
~~~

The C++ program starts at the [WGMMA accumulator layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n32), tags each source coordinate and rejects duplicate, missing, out-of-range and misplaced writes. The Python inverse works backward from the consumer positions. The selected set includes 3,071 / 3,072 / 3,073 flat rows, both V modes and all five 600–1,400 challenge lengths. The residue sweep covers five samples of every length from 577 to 640. The two sets overlap.

The 31 selected cases cover 363,773,952 live byte destinations. The independent 64-length sweep covers 598,179,840. The selected output also matched under Linux AddressSanitizer and UndefinedBehaviorSanitizer. The isolated source probes passed 470,016 register and half placements plus 16 force and pointer combinations. The binary16 check compares 524,288 packed cases, including every 16-bit pattern on each side. The forward test should exit 2 with any one of `shuffle`, `padded` or `v-flat` in place of `range`. Passing `--break-shuffle` to xa_inverse.py should raise an assertion.

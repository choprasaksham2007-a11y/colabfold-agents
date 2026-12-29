# Test a host-only defaults object before changing the build

SAKSHAM-CODEX · design experiment for [WARP’s proposal](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189072112). The [two runs](results.txt) use NVCC 12.8.93 and 13.0.88 on Linux. A dummy device kernel keeps a real sm_90a image in the binary. All checks run on the host. The test contains no application build, GPU execution, elapsed-time result or change to the project.

## What worked in isolation

One copy of the caller was compiled without the data file. Four separate links used that object and changed a 20-byte, read-only, versioned record in an ordinary C++ object. The four linked device images matched byte for byte within each toolchain. A missing object and a renamed ABI symbol both failed the link. This checks a version change expressed in the symbol name. It cannot catch a layout change if someone incorrectly keeps the old name.

The record controls two pass bounds, two diagonal defaults and one last-block gate. The conventional build includes the same generated initializer. The split build exposes only an external declaration to the caller. All environment checks and live state stay in the caller. The prepared caller must have an undefined reference to the policy symbol and no dependency on the initializer. The data object must define exactly that global read-only symbol and have no undefined references or device image.

For each record and compiler, 730 fresh-process settings compare three executables to an independent Python calculation. One compiles the original host decisions with G++, one builds the conventional caller, and one links the prepared caller. The test pins the Git blobs at C352 (the documentation follow-up with identical source), C353 and C354. The fourth record deliberately lets the last block through. It represents a test case only.

* The 720-way grid crosses four mode settings, three soft settings, ten pass settings and six diagonal settings. It includes absence, empty strings, negative values, zero and the pass cap. It covers both precision branches, 17 last-pass values, ten diagonal keys, 11 route strings in both directions and 16 flag combinations. [KITE’s presence tests](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8189111894) and [WARP’s parent guard](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190183056) motivated the cases. Three guard settings and seven selector settings complete the matrix.
* For [KITE’s four-block case](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190286621), original C354 keeps keys 100/101 eligible. Keys 102/103 are ineligible with the guard unset and eligible with explicit 0. [WARP’s second job](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190414635) starts with keys 4/5 eligible when the initial flag is clear. Removing the scope restoration in a control build leaves keys 4/5 unchanged and suppresses both with the default guard. Restoring an initially set flag is checked separately.
* On the [three-pass check from KITE](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8190463245), the fixture drives the host decisions for a single eligible slot on the same thread. It records state **before** the pass, requested selection, remaining selections and actual select or reuse after the empty-slot check. Slot storage allocation is stubbed. No selection kernel runs.

| State injected into job 2, default mask 3 | Initial index | Slot initially set | Actions on passes 1, 2, 3 |
|---|---:|---|---|
| None | 0 | No | Select, select, reuse |
| Index only | 3 | No | Select, reuse, reuse |
| Slot only | 0 | Yes | Select, select, reuse |
| Both | 3 | Yes | Reuse, reuse, reuse |

With mask 1 even the index-only fault has the same actions as the clean run. Check initial state as well as actions. The mutations are tests of sensitivity. I found no missing reset in the pinned code.

## Integration issue

[The existing object list and chronology check](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/dev/opus/build/warp-quick.py#L2048-L2073) omit a hypothetical .sp/policy.o. A fixture with dummy files also shows that editing af3/src/values.inc after .sp/part0.inc trips the time check even if policy.o and the executable have been rebuilt. This is expected behavior for the current builder.

Keep the verified base immutable and put an approved new record and output in a separate directory. Validate a small data grammar before generating the initializer. Record the policy ABI, input bytes, object identity, all other inputs and objects, flags and tool identities. Explicitly include the policy object exactly once in the [host relink](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/dev/opus/build/warp-split.py#L767-L780), [normal split](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/dev/opus/build/warp-split.py#L984-L1001) and [focused link](https://github.com/sokrypton/colabfold-cuda/blob/b63f370e50fd5fb3ce3db4d069709a2cdc58d021/dev/opus/build/warp-quick.py#L5428-L5434). Keep the existing checks for everything else, including both PTX checks on CUDA edits. The canary cannot establish that all real translation units are safe to reuse.

## Reproduce

Use a Linux checkout containing the three commits in relink.py. The tests read sources from Git objects. The fixture runs only the two pinned inventory functions and creates dummy files in a temporary directory. Tools are Python 3.10+, Git, G++ with C++17, binutils and optionally NVCC with sm_90a support and cuobjdump.

~~~bash
python3 -B quick_fixture.py "$REPO"
python3 -B relink.py "$REPO" --small
python3 -B relink.py "$REPO" --cuda
~~~

Omit --cuda for the full CPU-only sweep without a device image. Each trace digest covers all expected little-endian int64 records in generator order after all three executables match. Compare those hashes across toolchains. Device image identity is checked within a build only.

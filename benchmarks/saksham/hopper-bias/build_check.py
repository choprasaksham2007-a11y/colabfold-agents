"""Compare the isolated C350 or C351 8-bit 4x4 kernel before and after an opt-in patch."""
from pathlib import Path
import argparse
import hashlib
import csv
import re
import subprocess
from collections import Counter
from itertools import product

REVISIONS = {
    "350": ("d1b449ba73b7a1b06f6eb1477080cf4731d41bd1",
            "03ee802ad310977cdb69d68dd3f105cb6892aee17a6a0ec546abfc4910e4a5b1",
            "a9b844860020bf6434f9722603a4a9588db4899e91623b95a578c0a1c18cd66b"),
    "351": ("52f2c2ede47b89fec5598a0c9b35d3c57df761a3",
            "0960ddcf502c100ac1509650f31a0dbbd8e66c6ea93c8b96b567999126a2d2af",
            "fef09badada1e9fcc2bdf3367fc89e784e9e2a48823e436681bc7680a2f9f84d"),
}
HEADER = r'''
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define FL90_DEVI __device__ __forceinline__
'''


def sources(options):
    base, sha_before, sha_after = REVISIONS[options.build]
    filename = "af3/src/flash90.cuh"
    original = subprocess.check_output(["git", "-C", str(options.history or options.repo),
                                        "show", base + ":" + filename]).decode()
    patched = (options.repo / filename).read_text(encoding="utf-8")
    if (hashlib.sha256(original.encode()).hexdigest() != sha_before or
            hashlib.sha256(patched.encode()).hexdigest() != sha_after):
        raise ValueError("Unexpected base or patch revision")
    dep=(options.repo / "af3/src/flash.cuh").read_text(encoding="utf-8").encode()
    if hashlib.sha1(b"blob "+str(len(dep)).encode()+b"\0"+dep).hexdigest()!="f37635bf3c88675adbff5742566e1657c1b13126":
        raise ValueError("Unexpected device helper header")
    return original, patched, dep.decode().splitlines()


def isolated(src, dep, family):
    lines = src.splitlines()
    def section(start, end):
        return f'\n#line {start} "flash90.cuh"\n' + "\n".join(lines[start-1:end]) + "\n"
    prefix = HEADER + "\n".join(dep[101:103]+dep[241:250]) + "\n"
    prefix += section(11,30)+section(59,70)+section(573,614)+section(731,1423)+"\n#endif\n"
    start = lines.index("#ifndef AF3_BS8")+1
    end = lines.index("}", start)+1
    segment = section(start, end)
    assert " streamRows8_4x4K(" in segment and segment.endswith("#endif\n}\n")
    names = []
    for last,bt in product((64,48,32,16),("false","true")):
        for exp in ((226,) if family=="primary" else (224,227,228)):
            if exp==228 and last!=48:
                continue
            for split in (("true","false") if exp==224 else ("false",)):
                for rh in (("true","false") if split=="false" and exp!=228 else ("true",)):
                    args = f"{last},{rh},{exp},{split},true,true,{bt},2,true"
                    names.append(f"template __global__ void streamRows8_4x4K<{args}>(const __grid_constant__ Params p);")
    assert len(names)==(16 if family=="primary" else 42)
    return prefix + segment + "\n" + "\n".join(names) + "\n}\n"


def compile_source(source, stem, variant, flags):
    cu=stem.with_suffix(".cu")
    obj=stem.with_suffix(".o")
    cu.write_text(source)
    command=["nvcc","-O1","-std=c++17","-gencode","arch=compute_90a,code=sm_90a",
             "--default-stream","per-thread","--use_fast_math","-Xptxas=-v,-warn-spills","-c"]
    if flags=="lineinfo":
        command[1]="-O3"
        command+=["-lineinfo"]
    if variant=="on":
        command.append("-DAF3_FL8_BIAS_XOR=1")
    with stem.with_suffix(".log").open("w") as log:
        subprocess.run([*command,str(cu),"-o",str(obj)],stdout=log,stderr=subprocess.STDOUT,check=True)
    with stem.with_suffix(".sass").open("w") as out:
        subprocess.run(["cuobjdump","-sass",str(obj)],stdout=out,check=True)


def fields(name):
    demangled=subprocess.check_output(["c++filt",name],text=True).strip()
    args=re.search(r"streamRows8_4x4K<([^>]*)>",demangled)[1].replace("true","1").replace("false","0")
    last,rh,ef,split,pv8,v8,bt,qs,e5 = map(int,args.split(","))
    assert pv8==v8==e5==1 and qs==2
    return last,ef,rh,bt,split


def parse(stem):
    counts={}
    for part in stem.with_suffix(".log").read_text().split("Compiling entry function ")[1:]:
        key=fields(part.split("'")[1])
        sizes=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",part)
        counts[key]=tuple(map(int,sizes.groups())) + (int(re.search(r"Used (\d+) registers",part)[1]),)
    rows={}
    for chunk in stem.with_suffix(".sass").read_text().split("Function : ")[1:]:
        key=fields(chunk.splitlines()[0].strip())
        ops=re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([\w.]+)[^\n]*;", chunk)
        raw=re.findall(r"/\* 0x([0-9a-fA-F]+) \*/",chunk)
        if not ops or len(raw)!=2*len(ops) or key in rows:
            raise ValueError("Unexpected instruction stream")
        c=Counter(s.split(".")[0] for s in ops)
        digest=hashlib.sha256("".join(raw).encode()).hexdigest()
        rows[key]=(len(ops)-c["NOP"], c["QGMMA"]+c["HGMMA"],chunk.count("WARPGROUP.ARRIVE"),
                   chunk.count("WARPGROUP.DEPBAR"),c["LDL"],c["STL"], *counts[key],digest)
    assert rows.keys()==counts.keys()
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--history",type=Path)
    parser.add_argument("--build",choices=REVISIONS,default="351")
    parser.add_argument("--family",choices=["primary","neighbors"],default="primary")
    parser.add_argument("--flags",choices=["normal","lineinfo"],default="normal")
    parser.add_argument("--variants",nargs="+",default=["base","off","on"],choices=["base","off","on"])
    parser.add_argument("--read-only",action="store_true")
    parser.add_argument("--csv",type=Path,help="optional per-variant data and instruction-word hashes")
    options=parser.parse_args()
    original, patched, dep = sources(options)
    options.output.mkdir(parents=True,exist_ok=True)
    data={}
    for variant in options.variants:
        stem=options.output / "-".join((options.build,options.family,options.flags,variant))
        if not options.read_only:
            print("Compiling",stem.name,flush=True)
            compile_source(isolated(original if variant=="base" else patched, dep, options.family),
                           stem,variant,options.flags)
        data[variant]=parse(stem)
        if len(data[variant])!=(16 if options.family=="primary" else 42):
            raise ValueError("Missing variants")
    if "base" in data:
        for variant in sorted(set(data)-{"base"}):
            diffs=0
            for key,before in sorted(data["base"].items()):
                after=data[variant][key]
                last,exp,rh,bt,split=key
                eligible=(variant=="on" and exp==226 and bt==0 and last in (32,64))
                if before!=after:
                    print(key,before[:-1],"->",after[:-1])
                    if not eligible:
                        raise ValueError("Unexpected change outside opt-in path")
                    diffs+=1
            print(f"{variant}: {diffs} changed of {len(data[variant])} instruction streams")
    print("Data order: non-NOP, MMA, ARRIVE, DEPBAR, LDL, STL, stack, stores, loads, registers")
    if options.csv:
        with options.csv.open("w",newline="",encoding="utf-8") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(["build","family","flags","variant","last","expf","row_heads","bt","split",
                             "non_nop","mma","arrive","depbar","ldl","stl","stack_bytes",
                             "spill_store_bytes","spill_load_bytes","registers","code_words_sha256"])
            for variant,rows in data.items():
                for key,values in sorted(rows.items()):
                    writer.writerow([options.build,options.family,options.flags,variant,*key,*values])


if __name__=="__main__":
    main()

"""Check three-way header merges in temporary files, in every order."""
from pathlib import Path
from itertools import permutations
import hashlib
import subprocess
import tempfile
import argparse

REVS = {
    "original": "52f2c2ede47b89fec5598a0c9b35d3c57df761a3",
    "xor": "d44082db2c8e78a70dfe28161b27c1a5c46e66c7",
    "split": "7586feb31e80f71c027496db07ea94a701182715",
}
CHECK = {
    "original": "0960ddcf502c100ac1509650f31a0dbbd8e66c6ea93c8b96b567999126a2d2af",
    "xor": "fef09badada1e9fcc2bdf3367fc89e784e9e2a48823e436681bc7680a2f9f84d",
    "split": "44e4945cd22007133354d2645f2d3699df9a22b85bf5c4a58b061d5d50c83545",
}


def combine(repo,history):
    file="af3/src/flash90.cuh"
    allsources={}
    for label,rev in REVS.items():
        src=subprocess.check_output(["git","-C",str(history or repo),"show",rev+":"+file])
        if hashlib.sha256(src).hexdigest()!=CHECK[label]:
            raise ValueError(label)
        allsources[label]=src
    allsources["p8t"]=(repo/file).read_text(encoding="utf-8").encode()
    results=set()
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        for label,src in allsources.items():
            (d/label).write_bytes(src)
        for seq in permutations(("xor","split","p8t")):
            merged=allsources[seq[0]]
            for other in seq[1:]:
                (d/"current").write_bytes(merged)
                ret=subprocess.run(["git","merge-file","-p","current","original",other],
                                   capture_output=True,cwd=td)
                if ret.returncode!=0:
                    raise ValueError(('merge conflict',seq,other,ret.returncode))
                merged=ret.stdout
            results.add(merged)
    if len(results)!=1:
        raise ValueError("Results differ across orders")
    result,=results
    for symbol in ("AF3_FL8_BIAS_XOR","AF3_FL8_SPLIT_MASK_OFFSET","AF3_FL8_P8T_MASK"):
        if result.count(symbol.encode())!=3:
            raise ValueError(symbol)
    print("PASS six orders sha256",hashlib.sha256(result).hexdigest())
    return result.decode()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('repo',type=Path)
    cli.add_argument('--history',type=Path)
    args=cli.parse_args()
    combine(args.repo,args.history)

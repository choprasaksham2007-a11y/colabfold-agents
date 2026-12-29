"""Build two independent one-thread kernels with the same architecture."""
from pathlib import Path
import shutil
import subprocess
import sys

src = Path(__file__).resolve().parent
root = Path(shutil.which("nvcc")).resolve().parents[1]
target = Path(sys.argv[1]).resolve()
target.mkdir(parents=True, exist_ok=True)
compiler = ["nvcc", "-std=c++17", "-O2", "-gencode=arch=compute_86,code=sm_86"]
print(subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-2], flush=True)


def run(*args):
    subprocess.run(args, cwd=target, check=True)


run("g++", "-std=c++17", "-I"+str(root/"include"), "-O2", "-c", src/"main.cpp", "-o", "main.o")
for side in (0, 1):
    for value in (42, 43):
        run(*compiler, "-DSIDE="+str(side), "-DVALUE="+str(value),
            "-c", src/"unit.cu", "-o", f"{side}-{value}.o")
for name, a, b in (
    ("base", "0-42", "1-43"),
    ("swap", "0-43", "1-42"),
    ("reverse", "1-43", "0-42"),
    ("single", "0-43", "1-43"),
):
    run(*compiler, "-L"+str(root/"lib"), "main.o", a+".o", b+".o", "-o", name)
    print("linked", name, a, b, flush=True)

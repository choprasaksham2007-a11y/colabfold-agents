"""Second calculation with the upstream parser, independent of GNU readelf."""
import collections
import hashlib
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

ref = "68fe7a5bc9ed9d45e8e1dd7070e4eac442a3190f:dev/fastcc/kernels.py"
source = subprocess.check_output(["git","-C",sys.argv[1],"show",ref])
if hashlib.sha256(source).hexdigest() != "4a61559aa2e26b74977713d3d1abf95eca741461916b9e9072c0ddbcafffedd2":
    raise ValueError("Unexpected comparator revision")
with tempfile.TemporaryDirectory() as tmp:
    code = Path(tmp)/"kernels.py"
    code.write_bytes(source)
    parse = runpy.run_path(str(code))["parse_cubin"]


def fingerprint(exe):
    counts = collections.Counter()
    with tempfile.TemporaryDirectory() as wd:
        subprocess.run(["cuobjdump","-xelf","all",exe], cwd=wd,
                       stdout=subprocess.DEVNULL, check=True)
        for file in Path(wd).glob("*.cubin"):
            arch = re.search(r"\.(sm_\d+[a-z]?)\.cubin$", file.name)[1]
            grouped = tuple(sorted(parse(file.read_bytes())))
            counts[arch, grouped] += 1
    return counts


folder = Path(sys.argv[2]).resolve()
reference = fingerprint(folder/"base")
assert __debug__ and sum(reference.values()) >= 2
for name, delta in [("swap",2),("single",1),("reverse",0)]:
    other = fingerprint(folder/name)
    result = (sum((reference-other).values()), sum((other-reference).values()))
    assert result == (delta,delta)
    print(name, result)

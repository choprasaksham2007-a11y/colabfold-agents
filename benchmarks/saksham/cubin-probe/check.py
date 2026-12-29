"""Cross-check a pinned comparison tool using GNU readelf and real GPU outputs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REF = "68fe7a5bc9ed9d45e8e1dd7070e4eac442a3190f"
SHA = "4a61559aa2e26b74977713d3d1abf95eca741461916b9e9072c0ddbcafffedd2"
CASES = {
    # Expected runtime, flat section difference, grouped image difference (each way).
    "base": ((42, 43), 0, 0),
    "swap": ((43, 42), 0, 2),
    "reverse": ((42, 43), 0, 0),
    "single": ((43, 43), 1, 1),
}


def capture(*args, cwd=None):
    return subprocess.run(args, check=True, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=30).stdout


def sections(cubin):
    """Independent ELF check for these two unmangled, uniquely named test kernels."""
    data = cubin.read_bytes()
    assert data[:4] == b"\x7fELF"
    rows = capture("readelf", "-SW", cubin).decode().splitlines()
    payload = {}
    for row in rows:
        match = re.match(r"\s*\[\s*\d+\]\s+(\.(?:text\.|nv\.constant)\S*)\s+PROGBITS\s+"
                         r"\S+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s", row)
        if not match:
            continue
        name, offset, size = match.groups()
        i, n = int(offset, 16), int(size, 16)
        assert name not in payload and n > 0 and i+n <= len(data)
        payload[name] = data[i:i+n]
    return payload


def inspect(exe):
    flat, images, mapping = Counter(), Counter(), {}
    with tempfile.TemporaryDirectory() as tmp:
        capture("cuobjdump", "-xelf", "all", exe, cwd=tmp)
        for file in Path(tmp).glob("*.cubin"):
            assert file.name.endswith(".sm_86.cubin")
            raw = sections(file)
            if not raw:  # Empty device runtime image in these builds.
                continue
            (op,) = [n.removeprefix(".text.") for n in raw if n.startswith(".text.")]
            assert op in {"read_left", "read_right"} and op not in mapping
            assert len(raw[".nv.constant3"]) == 4
            assert set(raw) == {".text."+op, ".nv.constant0."+op, ".nv.constant3"}
            mapping[op] = int.from_bytes(raw[".nv.constant3"], "little")
            # Second view: independently ask binutils to format the value.
            dump = capture("readelf", "-x", ".nv.constant3", file).decode()
            assert re.search(r"\b"+raw[".nv.constant3"].hex()+r"\b", dump)
            keys = tuple(sorted((n, sha256(b).hexdigest()) for n, b in raw.items()))
            images[("sm_86", keys)] += 1
            flat.update((n, "sm_86", h) for n, h in keys)
    assert sum(images.values()) == 2 and sum(flat.values()) == 6
    return flat, images, (mapping["read_left"], mapping["read_right"])


def diff(a, b):
    return sum((a-b).values()), sum((b-a).values())


def check(folder, script):
    baseline, grouped, _ = inspect(folder/"base")
    print("name GPU-left/right constant-left/right flat-diff image-diff comparator-exit")
    for name, (expected, n, m) in CASES.items():
        exe = folder/name
        replicas = [tuple(map(int, capture(exe).split())) for _ in range(2)]
        flat, images, constants = inspect(exe)
        assert constants == expected and replicas == [expected]*2
        assert diff(baseline, flat) == (n, n)
        assert diff(grouped, images) == (m, m)
        res = subprocess.run([sys.executable, "-IB", script, folder/"base", exe],
                             capture_output=True, text=True, timeout=30)
        assert res.returncode == int(n != 0) and not res.stderr, res
        assert f"sections 6 / 6, only in the first {n}, only in the second {n}" in res.stdout
        print(name, f"{replicas[0][0]}/{replicas[0][1]}", f"{constants[0]}/{constants[1]}",
              f"{n}/{n}", f"{m}/{m}", res.returncode)


if __name__ == "__main__":
    assert __debug__
    # The upstream CLI runs only after its exact source digest has been verified.
    content = capture("git", "-C", sys.argv[1], "show", REF+":dev/fastcc/kernels.py")
    if sha256(content).hexdigest() != SHA:
        raise ValueError("Unexpected comparator revision")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp)/"kernels.py"
        script.write_bytes(content)
        check(Path(sys.argv[2]).resolve(), script)

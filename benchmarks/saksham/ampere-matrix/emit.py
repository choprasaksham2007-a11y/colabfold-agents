"""Write two isolated GPU operations from an exact local Git revision to a scratch directory."""
import hashlib
from pathlib import Path
import subprocess
import sys

rev = '7154ec6602e964a030417122edddf578c29f7103'
base = 'b91d128ab8d21d91c26519b97404500c814d536e'
src, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)


def blob(name, want, commit):
    data = subprocess.check_output(['git', '--no-replace-objects', '-C', str(src), 'cat-file', 'blob',
                                    f'{commit}:{name}'])
    got = hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()
    if got != want:
        raise ValueError(f'{name} has unexpected blob {got}')
    return data


for name, want in [('af2triout12.h', '42454a17465b689c9cc4bd411fff8e67373ebf21'),
                   ('af2triout12_tu.cu', '519e434e96bc5d78929a82d4171a5eb632a7f540')]:
    (out / name).write_bytes(blob('af2/src/' + name, want, rev))

parts = ['#include "af2triout12.h"', '#include <type_traits>', 'namespace baseline {',
         '#define LF_M8N8K4 0', '#define LF_REG_STAGES 0', '#define LF_TRIOUT_VST12 0',
         '#define LF_WIDEGEMM80 0', '#define LF_AF3_STATS8 0']


def extract(name, want, *ranges):
    path = 'af3/src/' + name
    src1 = blob(path, want, base)
    if src1 != blob(path, want, rev):
        raise ValueError('baseline changed')
    lines = src1.decode().splitlines()
    for first, last in ranges:
        parts.append(f'#line {first} "{path}"')
        parts.extend(lines[first - 1:last])


extract('common.cuh', '1ee498d2e70a604ba384640561508d6221321b17', (3870, 3876))
extract('pair16.h', '981ef2d6b2a95d009679a29029ba6a3828e5a452', (21, 23))
extract('flash.cuh', '3f31e0f521ff65c99a2283e9f5de59c5ed79c4af',
        (117, 134), (176, 179), (184, 191), (228, 237), (315, 323))
extract('fusedtriangle.cuh', '35b74827bfadb168c162205f67c4e6c499683319', (47, 70), (275, 280))
extract('fused256.cuh', '529cdf6f4ee51d6c94e91708b80107989a725a10',
        (37, 43), (354, 354), (363, 369), (372, 372), (377, 384), (405, 1007))
parts.append('} // namespace baseline')
(out / 'baseline.cuh').write_bytes(('\n'.join(parts) + '\n').encode())

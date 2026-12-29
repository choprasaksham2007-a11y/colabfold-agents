"""Use the exact half guards from C356 and C357 in the existing synthetic test."""
from hashlib import sha1
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise ValueError('Assertions required')
if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ['bits']):
    raise ValueError('usage: emit.py local-repo [bits]')
root = Path(__file__).resolve().parent
rev = '0ecefc84fb46c8208424f62116b00ead3a022cf6'
prev = 'df8921963588c66c1b719810976a1fbf47a85bc6'
archived = '015fd075bcae25503922c45d7b67ce119ca8f788'
proposal = 'cae1663dbb0cf2c25ac953cc42f6011822d7878f'


def checked(data, oid):
    assert sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == oid
    return data.decode('utf-8').splitlines()


def read(commit, name, oid):
    data = subprocess.check_output(['git', '--no-replace-objects', '-C', sys.argv[1],
                                    'cat-file', 'blob', commit + ':af3/src/' + name])
    return checked(data, oid)


def replace(text, find, sub):
    if text.count(find) != 1:
        raise ValueError(find[:48])
    return text.replace(find, sub)


def part(lines, start, end):
    return '\n'.join(lines[start - 1:end])


current = read(rev, 'fp8pair.cu', '04e29de83d6d2705b161ac570586dbb7b5e1723b')
assert current == read(prev, 'fp8pair.cu', '04e29de83d6d2705b161ac570586dbb7b5e1723b')
candidate = read(proposal, 'fp8pair.cu', '3f656d1e9ddb661927432d9b12bf5e393fd35845')
old = read(archived, 'fp8pair.cu', 'add4fb2deeac95875db6904270c27ace07a74000')
assert len(old) == len(candidate) == len(current)
assert [i for i, (a,b) in enumerate(zip(candidate,current),1) if a != b] == [70,666]
assert [i for i, (a,b) in enumerate(zip(old,candidate),1) if a != b] == [174,176,177,443,444,447,448]
helper = part(current, 174, 178)
if sys.argv[2:]:
    code = (root / 'bits.cu').read_text(encoding='utf-8')
    code = replace(code, '// PREDICATE', helper)
    code = replace(code, '// FRAGMENT', part(current, 419, 451))
    print(code)
    sys.exit(0)

# Reuse the exact same inputs, reference, and CSV layout. Only the third
# implementation changes. Verify even the unchanged inputs against the new revision.
orig = read(archived, 'flash90.cuh', '088bf77c501200b6c0e9d1e8e350dcebbcc4076d')
ref = read(rev, 'flash90.cuh', '16cc5092ef1493d9e54c06c42accb9804711a82c')
prior = root.parent / 'finite-recheck' / 'emit.py'
checked(prior.read_bytes().replace(b'\r\n',b'\n'), '0c30de51a914fe1aab1c9928472b6c029300f497')
text = subprocess.check_output([sys.executable, '-IB', str(prior), sys.argv[1]], text=True)
for lo, hi in [(2081,2090), (2185,2196), (2202,2212), (2233,2252)]:
    block = part(ref, lo + 58, hi + 58)
    assert part(orig, lo, hi) == block and text.count(block) == 1
for lo, hi in [(136,173), (419,439), (491,503), (518,540)]:
    assert part(old, lo, hi) == part(current, lo, hi) and part(current, lo, hi) in text

prefix, kernel = text.split('template<bool fix>\n')
kernel, host = kernel.split('int main()')
first = kernel.index("if constexpr(fix) {\n            // KITE's suggested test.")
last = kernel.index(part(old,441,482),first)
before = kernel[:first] + kernel[last:]
assert 'fix' not in before
after = replace(before, part(old,441,482), part(current,441,482))
prefix = replace(prefix, part(old,174,178), part(old,174,178) + '\n' + helper)
before = replace(before, 'void fused(', 'void fused_before(')
after = replace(after, 'void fused(', 'void fused_release(')
host = replace(host,'fused<false><<<','fused_before<<<')
host = replace(host,'fused<true><<<','fused_release<<<')
print(prefix + before + after + 'int main()' + host, end='')

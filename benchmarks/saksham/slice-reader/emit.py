"""Emit standalone synthetic gather/reduce tests from a pinned local source snapshot."""
from pathlib import Path
import hashlib
import subprocess
import sys

root = Path(__file__).resolve().parent
rev = 'b622648d71bf8fdeaaed00bfbee5836bda4f28df'


def get(name, want):
    data = subprocess.check_output(['git', '--no-replace-objects', '-C', sys.argv[1],
                                    'cat-file', 'blob', rev + ':af3/src/' + name])
    if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() != want:
        raise ValueError(name)
    return data.decode().splitlines()


a = get('atom.cuh', 'a1b2bfb74212f78f4d8279f301e204f03f4c15a6')
d = get('diffusion.cuh', '02183425d00824d2a5e8fa7bcc107189e65f6391')
c = get('common.cuh', '26d9cd5fed4b73236f0433da2bd2b923766ee481')
s = get('sampler.cuh', '124e8f8d8b34e12422bce25dc69e5526647c97d6')
if not ('nP4 = nSnProj >> 2' in s[1345] and 'nSnProj4 + t' in s[633]):
    raise ValueError('copy contract changed')


def lines(f, p, q):
    return '\n'.join(f[p-1:q]) + '\n'


common = lines(c, 2764, 2766) + lines(c, 2768, 2770) + '#endif\n'
common += lines(c,4227,4233) + lines(a,16,16) + lines(d,681,681)
plain = lines(a,2836,2903)
norm = lines(d,2711,2820)
kernels = ''
for arm, extra, addr in [
        ('copybuf', '', 'reinterpret_cast<const float4*>(snProj)'),
        ('indexbuf', ', const int* __restrict__ level',
         'reinterpret_cast<const float4*>(snProj) + size_t(__ldg(level))*tokens*(cp8<<1)'),
        ('addrbuf', ', const unsigned long long* __restrict__ address',
         'reinterpret_cast<const float4*>(__ldg(address))')]:
    kernels += 'namespace '+arm+' {\n'
    for orig in (plain,norm):
        src='reinterpret_cast<const float4*>(snProj)'
        if orig.count(src)!=1 or orig.count(') {\n  __shared__')+orig.count(') {\n  constexpr bool RAW')!=1:
            raise ValueError('kernel changed')
        # Preserve the existing conditional load and insert the source offset once.
        before,after=orig.split(') {\n',1)
        if before.count('snProj') != 1:
            raise ValueError('signature')
        kernels += before + extra + ') {\n' + after.replace(src,addr)
    kernels += '}\n'

code = (root/'gather.cu').read_text()
if code.count('// KERNELS') != 1 or code.count('// COPY') != 1:
    raise ValueError('markers')
print(code.replace('// KERNELS',common+kernels).replace('// COPY',s[633].strip()))

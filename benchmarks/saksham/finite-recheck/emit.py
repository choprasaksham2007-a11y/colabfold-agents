"""Run the pinned 015fd075 reduction with exact biases, masks and a native Ampere MMA probe."""
import hashlib
from pathlib import Path
import subprocess
import sys

home = Path(__file__).resolve().parent
rev = '015fd075bcae25503922c45d7b67ce119ca8f788'


def read(path, digest):
    data = subprocess.check_output(['git', '--no-replace-objects', '-C', sys.argv[1],
                                    'cat-file', 'blob', rev + ':af3/src/' + path])
    if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != digest:
        raise ValueError(path)
    return data.decode().splitlines()


f = read('fp8pair.cu', 'add4fb2deeac95875db6904270c27ace07a74000')
if sys.argv[2:] == ['pack']:
    pack = (home/'pack.cu').read_text()
    if pack.count('// REPACK') != 1:
        raise ValueError('packing harness')
    print(pack.replace('// REPACK', '\n'.join(f[182:258])))
    sys.exit(0)
if len(sys.argv) != 2:
    raise ValueError('expected repo and optional pack')
s = read('flash90.cuh', '088bf77c501200b6c0e9d1e8e350dcebbcc4076d')
code = (home.parent/'finite-shift'/'shift.cu').read_text()
if hashlib.sha256(code.encode()).hexdigest() != '51824c0a2ed7557074db4a429c09b11da795fb1a8cf0f08c22b0e547b603c933':
    raise ValueError('Use the matching finite-shift harness')


def replace(label, text):
    global code
    if code.count(label) != 1:
        raise ValueError(label)
    code = code.replace(label, text)


replace('switch(c.mask){', '''if(c.mask>=100) return c.mask<200 || t!=c.pos || k>=c.mask-200;
    switch(c.mask){''')
replace('template<bool fix>', (home/'mma.cuh').read_text() + '\ntemplate<bool fix>')
replace('for(int kt=lane/4;kt<tiles;kt+=8){', '''uint32_t fragment[16]={};
    if(c.mask>=100 && c.mask<200) probe(c.low,c.mask-100,fragment);
    for(int kt=lane/4;kt<tiles;kt+=8){''')
for t in ['j', 'kt']:
    replace(f'c.low+({t}==c.pos?4:0)',
            f'c.low+(c.mask<100 && {t}==c.pos ? (c.low>=16384 || c.low<-8192 ? 32 : 4) : 0)')
replace('d[i]=lo|(hi<<16);',
        'd[i]=(c.mask>=100 && c.mask<200 && kt==c.pos) ? fragment[i] : lo|(hi<<16);')
replace('// NEW_LSE', '''if constexpr(fix) {
            // KITE's suggested test. Each restored half has its own mask bit.
            for (int i=0;i<16;i++) {
                unsigned flags=(mInf>>(2*i))&3u;
                badBits |= ((d[i]&0xffffu)==0xfc00u) && !(flags&1u);
                badBits |= ((d[i]>>16)==0xfc00u) && !(flags&2u);
            }
        }
        // NEW_LSE''')
replace('0,-4,-4992,-4996,-5000,-5004,-6144,-8192',
        '0,-4,-4992,-4996,-5000,-5004,-6144,-8192,-65504,-32768,16384,65472')
replace('Case* in=nullptr;', '''for (int low : {-65504,-61440,-61408,61408,61440,65504})
        for(int pos=0;pos<16;pos++)for(int count=0;count<=64;count++)
            for(int thr:{40,50}) {
                cases.push_back({pos,low,100+count,thr});
                if(low==-65504) cases.push_back({pos,low,200+count,thr});
            }
    Case* in=nullptr;''')
for label, src, start, end in [
    ('HELPERS',f,136,178), ('RESTORE',f,419,439), ('NEW_LSE',f,441,482),
    ('NEW_WEIGHT',f,491,503), ('NEW_MASK',f,518,540),
    ('WARP',s,2081,2090), ('ORIG_LSE',s,2185,2196),
    ('ORIG_WEIGHT',s,2202,2212), ('ORIG_MASK',s,2233,2252)]:
    replace('// '+label, '\n'.join(src[start-1:end]))
print(code)

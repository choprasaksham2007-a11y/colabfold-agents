"""Probe C354's existing split inventory on a private fixture. Never modify a checkout."""
from pathlib import Path
import os,re,sys,subprocess,tempfile,hashlib
from relink import versions,git
def require(test,message):
    if not test:raise ValueError(message)
def extract(repo):
    path='dev/opus/build/warp-quick.py'
    buf=git(repo,'show',versions[354][0]+':'+path)
    assert hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest()=='a4cabfaf2ca10bb93ab50aeb66fd7e6d11279d60'
    lines=buf.decode().splitlines()
    isolated='\n'.join(lines[249:265]+lines[2047:2073])
    assert isolated.count('def ')==3 and isolated.count('require(')==4
    data={'require':require,'re':re}
    exec(compile(isolated,'pinned split inventory','exec'),data)
    return data['snapshot'],data['split_files']
def main(repo):
    assert __debug__
    if os.name!='posix':raise SystemExit('The upstream snapshot requires POSIX paths. Run this fixture under Linux.')
    snapshot,inventory=extract(repo)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def add(name,t):
            p=root/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('test file\n')
            stamp=1800000000+t
            os.utime(p,(stamp,stamp))
            return p
        for name in ('af3/src/af3.cu','af3/src/fp8pair.cu','cpp/featurise/standalone.cpp'):
            add(name,1)
        defaults='af3/src/values.inc'
        add(defaults,1)
        add('.sp/part0.inc',2)
        for name in ('.sp/p0.o','.sp/p1.o','.sp/fp8pair.o','cpp/featurise/standalone.o'):
            add(name,3)
        policy=add('.sp/policy.o',4)
        add('cf-af3-sp',5)
        inputs=snapshot(root)
        assert defaults in inputs
        files,binary=inventory(root,inputs)
        assert len(files)==4 and policy not in files and binary==root/'cf-af3-sp'
        print('Existing inventory',','.join(f.name for f in files),'omits policy.o')
        changed=add(defaults,6)
        changed.write_text('{1,1,0,3,1}\n')
        os.utime(changed,(1800000006,1800000006))
        add('.sp/policy.o',7)
        add('cf-af3-sp',8)
        # Run again even after both the new object and output executable have been written.
        try:inventory(root,snapshot(root))
        except ValueError as e:
            assert 'updated after the build began' in str(e)
            print('Post-marker data edit rejected even with a newer object and executable')
        else:raise AssertionError('Changed split accepted')
if __name__=='__main__':main(Path(sys.argv[1]))

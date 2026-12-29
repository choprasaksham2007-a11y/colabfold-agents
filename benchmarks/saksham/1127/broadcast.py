"""Isolated broadcast-add measurements on generated numeric arrays."""
import argparse
import csv
import hashlib
import subprocess
from pathlib import Path
import random
import statistics
from itertools import product
from driver import GPU, ROOT, i, u64, c, guard, compile_code
import numpy as np

def kernel(repo, commit, stop, digest):
    src = subprocess.check_output(['git', '-C', str(repo), 'show',
                                   commit + ':af3/src/diffusion.cuh']).decode('utf-8')
    part = src[src.index('__global__ void baseplusK('):].split(stop,1)[0]
    if hashlib.sha256(part.encode()).hexdigest() != digest:
        raise ValueError('Expected a different kernel at ' + commit)
    return part


def source(repo):
    old = kernel(repo, 'ba5b49a73747bd73c1c47f985e740542d03ba6f2', 'inline void setNoise(',
                 'df300940edd12cefb3291c665e8c1a43897b6d5dd6c6b3ce830054491684404a')
    pr = kernel(repo, 'be84c3a8e0c4aa5a3c87d02cd5d2b2a13a53e092', 'inline void launchBasePlus(',
                'cd5af365dc7f71dadefe7ec19ce5235c957cbbf02b65550cd39bacbdaf548897')
    opts = '''
// For a packed tensor [s,n,c], a two-dimensional grid gives s directly.
// Every block belongs to one plane. No runtime divide for the row or plane.
extern "C" __global__ void Plane(const float4* __restrict__ x, const float4* __restrict__ y,
                                 float4* __restrict__ z, unsigned plane, unsigned width) {
    unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= plane) return;
    unsigned col = width == 96u ? u % 96u : u % width;
    float4 xv = __ldg(x + u);
    float4 yv = __ldg(y + (size_t)blockIdx.y * width + col);
    z[(size_t)blockIdx.y * plane + u] = make_float4(xv.x+yv.x, xv.y+yv.y, xv.z+yv.z, xv.w+yv.w);
}
'''
    return ('typedef unsigned long long uintptr_t;\n' +
            'extern "C" ' + old.replace('baseplusK(', 'Old(') +
            'extern "C" ' + pr.replace('baseplusK(', 'Proposed(') + opts)


class Case:
    def __init__(self,gpu,shape,offsets=(0,0,0),seed=619):
        s,n,w=shape
        self.gpu=gpu
        rng=np.random.default_rng(seed)
        self.count=s*n*w
        self.shape=shape
        self.offsets=offsets
        self.zoff=16+offsets[2]
        self.items=self.count+self.zoff+16
        self.arrays=[]
        self.ptr=[]
        for count,off in zip((n*w,s*w,self.count),offsets):
            pad=off+16
            ptr=gpu.alloc((pad+count+16)*4)
            self.ptr.append(ptr+pad*4)
            if len(self.ptr)<3:
                x=rng.standard_normal(count,dtype=np.float32)
                self.arrays.append(x)
                gpu.send(self.ptr[-1],x)
            else:
                self.start=ptr
        self.packed=w%4==0 and all(addr%16==0 for addr in self.ptr)
        args=[u64(addr) for addr in self.ptr]
        shape_args=[i(s),i(n),i(w)]
        old_grid=((self.count+255)//256,1,1)
        groups=self.count//4 if self.packed else self.count
        pr_grid=((groups+255)//256,1,1)
        self.fns={
            'Old':gpu.make_launch('Old',old_grid,(256,1,1),args+shape_args),
            'Proposed':gpu.make_launch('Proposed',pr_grid,(256,1,1),args+shape_args+[c.c_bool(self.packed)]),
        }
        if self.packed and s<=65535 and n*(w//4)<=2**32-1:
            plane=n*(w//4)
            self.fns['Plane']=gpu.make_launch('Plane',((plane+255)//256,s,1),(256,1,1),
                                              args+[c.c_uint(plane),c.c_uint(w//4)])

    def verify(self):
        s,n,w=self.shape
        a,b=self.arrays
        ref=(a.reshape(1,n,w)+b.reshape(s,1,w)).ravel().view('uint32')
        host=np.empty(self.items,dtype=np.uint32)
        for name,fn in self.fns.items():
            host.fill(0x7fc0a55a)
            self.gpu.send(self.start,host)
            fn()
            self.gpu.get(host,self.start)
            if not np.array_equal(host[self.zoff:self.zoff+self.count],ref):
                raise AssertionError((name,self.shape,self.offsets,'output mismatch'))
            if not (np.all(host[:self.zoff]==0x7fc0a55a) and np.all(host[-16:]==0x7fc0a55a)):
                raise AssertionError((name,self.shape,self.offsets,'guard corrupted'))
        for src,ptr in zip(self.arrays,self.ptr):
            result=np.empty_like(src)
            self.gpu.get(result,ptr)
            assert np.array_equal(src.view('uint32'),result.view('uint32'))


def verify(g,seed):
    count=0
    variants=0
    for w in (1,3,4,7,32,128,383,384,385,388,512):
        for offsets in product(range(4),repeat=3):
            case=Case(g,(3,7,w),offsets,seed)
            case.verify()
            count+=1
            variants+=len(case.fns)
            g.clear()
    for shape in [(1,1,4),(1,255,4),(1,256,4),(1,257,4),(2,113,1024),
                  (1,200,384),(1,1400,384),(200,200,384),(200,400,384),(7,131,12)]:
        case=Case(g,shape,seed=seed)
        case.verify()
        count+=1
        variants+=len(case.fns)
        g.clear()
    print('Verification passed',count,'shapes and offset combinations,',variants,
          'GPU launches vs CPU binary32, guards and inputs intact, seed',seed,flush=True)


def bench(g,seed):
    rng=random.Random(seed)
    filename=ROOT/f'local-{seed}.csv'
    with filename.open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['seed','s','n','width','batch','position','variant','repeats','us'])
        for s,n in [(200,200),(200,400),(1,200),(1,400),(1,1400)]:
            print('GPU state',guard(),flush=True)
            case=Case(g,(s,n,384),seed=seed)
            case.verify()
            repeats=12 if s==200 else 120
            logs={name:[] for name in case.fns}
            for fn in case.fns.values():
                g.timing(fn,repeats)
            for iteration in range(12):
                order=list(case.fns)
                rng.shuffle(order)
                for step,seq in enumerate((order,order[::-1])):
                    for pos,name in enumerate(seq):
                        t=g.timing(case.fns[name],repeats)
                        logs[name].append(t)
                        writer.writerow([seed,s,n,384,2*iteration+step,pos,name,repeats,t])
                out.flush()
            print('median us',s,n,' '.join(f'{k}={statistics.median(v):.3f}' for k,v in logs.items()),flush=True)
            g.clear()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['verify','bench','compile'])
    ap.add_argument('repo',type=Path,help='Local CUDA checkout containing both commits')
    ap.add_argument('--seed',type=int,default=619)
    args=ap.parse_args()
    code=source(args.repo)
    if hashlib.sha256(code.encode()).hexdigest() != 'f3ccfcdd09804eecaa8cb899476de6d5c1b6e01ac4e75d371fd25a61e355b743':
        raise RuntimeError('Unexpected translation unit')
    if args.mode=='compile':
        for name in ('sm_86','sm_90a'):
            data,log=compile_code(code,name,binary=True,options=('--use_fast_math',))
            print(name,len(data),log)
    else:
        gpu=GPU(code,options=('--use_fast_math',))
        try:
            (bench if args.mode=='bench' else verify)(gpu,args.seed)
        finally:
            gpu.close()

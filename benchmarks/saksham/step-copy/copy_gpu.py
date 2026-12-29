"""Synthetic vector replay check. No application initialization. Windows, Driver + NVRTC."""
from pathlib import Path
from itertools import permutations
import random,sys,csv
from driver import GPU,cuda,ck,p,ref,size,i,u64,guard
from copy_audit import function,audit
import numpy as np

class Graph:
    def __init__(self,g,runs):
        self.g=g
        graph=p()
        self.obj=p()
        ck(cuda.cuStreamBeginCapture_v2(g.stream,1))
        for run in runs:run()
        ck(cuda.cuStreamEndCapture(g.stream,ref(graph)))
        try:
            count=size()
            ck(cuda.cuGraphGetNodes(graph,None,ref(count)))
            assert count.value==len(runs)
            ck(cuda.cuGraphInstantiateWithFlags(ref(self.obj),graph,u64(0)))
        finally:
            ck(cuda.cuGraphDestroy(graph))
    def run(self):
        ck(cuda.cuGraphLaunch(self.obj,self.g.stream))
    def close(self):
        ck(cuda.cuGraphExecDestroy(self.obj))

def case(g,seed,a,b,nodes,log,bench):
    rng=np.random.default_rng(seed)
    def upload(x):
        addr=g.alloc(x.nbytes)
        g.send(addr,x)
        return addr
    def get(x,buf):
        out=np.empty_like(x)
        g.get(out,buf)
        return out
    def ints(shape):
        return rng.integers(0,2**32,shape,dtype=np.uint32)
    idx=rng.permutation(nodes).astype(np.int32)
    levels=ints((nodes,))  # any 32 bit pattern, no math
    A=ints((nodes,a,4)); B=ints((nodes,b,4))
    # Alternating addresses, nonconstant step, distinct row canaries on outputs.
    pa=upload(A);pb=upload(B);pi=upload(idx);pl=upload(levels)
    da=ints((a+2,4));db=ints((b+2,4))
    noise=ints((3,));offs=ints((8,)).view(np.uint64)
    xa=upload(da);xb=upload(db);xl=upload(noise);xo=upload(offs)
    sep=2+(seed%3)
    grid=sep+(max(a,b)+255)//256
    norm,raw=11059200,5529600
    base=0x1000000df
    def launch(j,omit,slot,rs,enabled=True):
        params=[u64(pi),i(j),i(sep),u64(xl+4),u64(pl if enabled else 0),
                u64(xa+16),u64(pa),size(0 if omit else a),
                u64(xb+16),u64(pb),size(b),u64(norm),u64(raw),
                i(slot),size(base),i(2),i(rs),u64(xo+8)]
        return g.make_launch('copyTest',(grid,1,1),(256,1,1),params)
    def reset():
        for addr,arr in [(xa,da),(xb,db),(xl,noise),(xo,offs)]:g.send(addr,arr)
    def verify(j,omit,slot,rs,enabled=True):
        s=int(idx[j])
        first,second=da.copy(),db.copy()
        if not omit:first[1:-1]=A[s]
        second[1:-1]=B[s]
        old,after=noise.copy(),offs.copy()
        if enabled:old[1]=levels[s]
        pos=s if slot<0 else slot
        if rs:pos=base+max(0,s-2)*rs if slot<0 else rs*slot
        after[1:3]=(pos*norm,pos*raw)
        assert np.array_equal(get(da,xa),first)
        assert np.array_equal(get(db,xb),second)
        assert np.array_equal(get(noise,xl),old)
        assert np.array_equal(get(offs,xo),after)
        # A forced downstream use would see stale data. Ensure the test can tell.
        if omit:assert not np.array_equal(get(da,xa)[1:-1],A[s])
    count=0
    for j in range(nodes):
        for omit in [False,True]:
            slot=j%3 if (j//2)%2 else -1
            rs=251 if (j%2) else 0
            enabled=bool(j%3)
            reset()
            launch(j,omit,slot,rs,enabled)()
            verify(j,omit,slot,rs,enabled)
            count+=1
    graphs=[]
    try:
        for omit in (False,True):
            reset()
            replay=Graph(g,[launch(j,omit,-1,0) for j in range(nodes)])
            graphs.append(replay)
            replay.run()
            verify(nodes-1,omit,-1,0)
            count+=1
        if bench:
            order=list(permutations('ABC'))*4
            random.Random(seed+a).shuffle(order)
            for it in range(4):
                for gr in graphs:gr.run()
            g.sync()
            for rep,keys in enumerate(order):
                times={}
                for key in keys:
                    # A and C run the same unmodified graph to measure drift.
                    times[key]=g.timing(graphs[int(key=='B')].run,6)/nodes
                log.writerow([seed,a//96,a,b,nodes,rep,''.join(keys),*(f'{times[k]:.7f}' for k in 'ABC')])
        for buf,x in [(pa,A),(pb,B),(pl,levels),(pi,idx)]:
            assert np.array_equal(get(x,buf),x)
    finally:
        g.sync()
        for gr in graphs:gr.close()
    g.clear()
    return count

def main(repo,seed,bench):
    gpu=GPU(function(audit(repo),True))
    report=Path(__file__).with_name(('pair-copy-' if bench else 'copy-check-')+str(seed)+'.csv')
    try:
        hits=0
        with report.open('x',newline='') as output:
            w=csv.writer(output,lineterminator='\n')
            w.writerow('seed n a b nodes rep order baseline_us omit_us control_us'.split())
            for a,b in [(1,1),(255,256),(256,257),(257,255),(511,513),(1025,1),(1,1025),(193*96,193*192)]:
                hits+=case(gpu,seed,a,b,7,w,False)
            for n in ([200,400,600,800,1000,1200,1400] if bench else [200]):
                print(n,guard(),flush=True)
                hits+=case(gpu,seed,96*n,192*n,16,w,bench)
        print('PASS',hits,'direct or graph checks, outputs / offsets / source bytes / sentinels / forced stale read',flush=True)
    finally:
        gpu.close()
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]),int(sys.argv[2]),'--bench' in sys.argv)

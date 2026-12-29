"""An independent backward schedule. Each four-wide group ends on the final residue."""
import sys,csv,itertools,pathlib,hashlib,collections

LENGTHS=(2,3,15,16,17,18,19,20,31,32,33,199,200,201)
KEYS='steps head width mode bridge request rep s shadow ready noise a b offset0 offset1 h r scale error'.split()
def check(path,fault):
    errors=collections.Counter()
    totals=collections.Counter()
    shadow_counts=collections.Counter()
    examples=[]
    with path.open(newline='') as f:
        records=csv.DictReader(f)
        assert records.fieldnames==KEYS
        for n,mode,bridge,request,rep in itertools.product(LENGTHS,range(3),range(2),range(2),range(2)):
            # Work backward from stopAt. Leave at least eight singleton replays and require two groups.
            start=n
            while start-4>=9:start-=4
            if (n-start)<8:start=n
            width=1 if start==n else 4
            head=0 if width==1 else start-1
            for s in range(1,n):
                rec=next(records)
                assert all(k in rec for k in KEYS) and len(rec)==len(KEYS)
                observed=tuple(int(rec[k]) for k in KEYS)
                single=s<start
                slot=0 if single else (s-n)%4
                at=slot if mode==2 else s if mode==1 else 0
                omit=bool(request and mode)
                stale=-37001 if rep else 0
                error=0
                which=s if mode==2 else 0
                if fault==1 and mode==2 and not single:
                    at=s%4
                    which=(s-slot)+at
                    if which!=s:errors[n]+=1
                if fault==2 and mode==0 and request:
                    omit=True
                    error=1
                    errors[n]+=1
                expected=(n,head,width,mode,bridge,request,rep,s,s if bridge else stale,
                          int(bridge and s>1),s,-37001 if omit else s+301,s,
                          at*8589934709,at*4294968029,which,which,which,error)
                assert observed==expected,(observed,expected)
                totals[n]+=1
                if not bridge and int(rec['shadow'])!=s:shadow_counts[n]+=1
                if mode==2 and request and bridge and not rep and ((n==17) or (n==200 and s in (11,12,13,15,16,199))):
                    examples.append([n,s,head,width,at,which,rec['noise'],rec['b'],rec['shadow'],rec['a']])
        assert next(records,None) is None
    assert sum(totals.values())==19008
    assert all(v==24*(n-1) and shadow_counts[n]==12*(n-1) for n,v in totals.items())
    if fault==1:
        assert errors[17]==64 and errors[200]==0 and errors[16]==0
    if fault==2:assert sum(errors.values())==3168
    return totals,errors,examples

def main(folder):
    if not __debug__:raise ValueError('Run with assertions on')
    failed=[]
    for i in range(3):
        p=folder/('run'+str(i)+'.csv')
        counts,bad,rows=check(p,i)
        if i:
            try:
                check(p,0)
            except AssertionError:
                pass
            else:
                raise ValueError('The baseline comparison missed fault '+str(i))
        print('fault',i,'rows',sum(counts.values()),'expected mismatches',sum(bad.values()),
              'sha256',hashlib.sha256(p.read_bytes()).hexdigest())
        failed.append(bad)
        if i==0:examples=rows
    assert all(sum(failed[x].values())>0 for x in (1,2))
    print('steps  rows  absolute-slot errors  omitted-fallback errors')
    for n in LENGTHS:
        print(n,counts[n],failed[1][n],failed[2][n])
    print('steps,s,head,width,slot,refilled_tag,level,projection,shadow,first')
    for row in examples:print(','.join(map(str,row)))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))

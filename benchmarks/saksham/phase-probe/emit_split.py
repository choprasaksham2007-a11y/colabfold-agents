"""Reuse the previous synthetic graph recorder. Add the pinned multi-span planner."""
import sys,subprocess,hashlib
from pathlib import Path
repo=Path(sys.argv[1])
base=Path(sys.argv[2]) # parent of the step-copy and loop-index directories
sys.path.insert(0,str(base/'step-copy'))
from copy_audit import read,audit
assert __debug__
audit(repo)
s=read(repo,'sampler.cuh','28ff22db11680eb7347b8cbb4454df9959fa798a')
b=(base/'loop-index/probe.cu').read_bytes().replace(b'\r\n',b'\n')
assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='e80cac46b03224ac6d7ce4a12518db91d18704d8'
test=b.decode().splitlines()
def take(source,a,b):
    return '\n'.join(source[a-1:b])
def use(a,b):
    print(take(s,a,b))
recorder=take(test,1,79)
# The trace records the body arguments on device. State[1] is unused by these
# isolated copies and counts all recorder calls, including any accidental repeats.
for before,after in [
    ('struct Log {int index,','struct Log {int stop,width,order,index,'),
    ('int stop,cudaGraphConditionalHandle cond','int stop,int width,cudaGraphConditionalHandle cond'),
    ('Log rec{};', 'Log rec{};rec.stop=stop;rec.width=width;rec.order=++v.state[1];'),
]:
    assert recorder.count(before)==1
    recorder=recorder.replace(before,after)
print(recorder)
print('''static void capture(cudaStream_t stream, View v, int stop, int width, int steps, bool bridge,
    bool request, int bug, cudaGraph_t body, cudaGraphConditionalHandle handle){
    const int mode=2;''')
snippet=take(test,97,115)
assert snippet.count('(steps+i)%4')==1 and snippet.count('omit,stop,handle')==1
print(snippet.replace('steps+i','stop+i').replace('omit,stop,handle','omit,stop,width,handle'))
print('}')
print('''static void experiment(cudaStream_t st,int qkWinA,int qkWinB,int workload,int cutStep,
    int trimCut,int steps,bool request,bool bridge,int bug){
    const int unroll=4;
    const int c0=1, cAtom=1;
    const bool wantSplit=cutStep<=steps, lateEligible=wantSplit;
    const bool qkWinOn=true;
    const size_t tomaRows=workload;
    const int winHeadEnv=-1;
    const bool finishToma=false;''')
use(1210,1210)
use(1499,1521)
print('int headCount=0; {')
use(1524,1534)
use(1547,1549)
print('headCount=headN;')
use(1553,1558)
print('''}
    if(headCount<1 || ph.empty())std::exit(3);
''')
print(take(test,123,142))
print('''    auto make=[&](const std::vector<TPh>& ph){
''')
use(1569,1588)
print('''        for(size_t i=0;i<ph.size();i++)
            capture(st,v,ph[i].stopAt,ph[i].bodySteps,steps,bridge,request,bug,bodies[i],hs[i]);
        cudaGraphExec_t exec=nullptr;CK(cudaGraphInstantiate(&exec,outer,0));
        CK(cudaGraphDestroy(outer));return exec;
    };
    auto first=make({{1+headCount,1,false,false,false,false,false}});
    auto rest=make(ph);''')
print(take(test,148,160))
print('''            if(idx.host[1]!=steps-1)std::exit(9);
            size_t i=0;
            for(const auto &t:log.host){
                const bool head=t.index<=headCount;
                while(i<ph.size() && t.index>=ph[i].stopAt)++i;
                if(t.index<1 || i>=ph.size())std::exit(8);
                int stop=head?headCount+1:ph[i].stopAt;
                int width=head?1:ph[i].bodySteps;
                int slot=int(t.offN/factor0);
                const int want=request?sentinel:t.index+301;
                if(t.stop!=stop || t.width!=width || t.order!=t.index ||
                   t.err || t.x!=want || t.noise!=t.index || t.y!=t.index ||
                   t.shadow!=(bridge?t.index:rep?sentinel:0) || t.ready!=(bridge && t.index>1) ||
                   t.offN!=factor0*slot || t.offR!=factor1*slot ||
                   t.byteTag!=t.halfTag || t.scaleTag!=t.halfTag)std::exit(7);
                std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\\n",
                     qkWinA,qkWinB,workload,cutStep,trimCut,int(request),int(bridge),bug,rep,t.index,headCount,
                     t.stop,t.width,slot,t.halfTag,t.noise,t.y);
            }
        }
    CK(cudaGraphExecDestroy(first));CK(cudaGraphExecDestroy(rest));
}
int main(int argc,char**argv){
    const int lo=argc>1?std::atoi(argv[1]):160,hi=argc>2?std::atoi(argv[2]):161;
    if(lo<97||hi>197||lo>hi)return 1;
    cudaStream_t st;CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    std::puts("a,b,rows,late,trim,skip,partial,fault,rep,s,head,stop,width,slot,tag,noise,projection");
    for(int b=lo;b<=hi;b++)for(int rows:{1500,1505}){
        for(int other:{0,1,2}){
            if(other && b!=160 && b!=161)continue;
            for(bool skip:{false,true})for(bool bridge:{false,true}){
                if(!other && (b!=160 && b!=161) && (!skip || !bridge))continue;
                for(int bug:{0,1})experiment(st,93,b,rows,other==1?158:201,other==2?119:201,200,skip,bridge,bug);
            }
        }
    }
    CK(cudaStreamDestroy(st));return 0;
}''')

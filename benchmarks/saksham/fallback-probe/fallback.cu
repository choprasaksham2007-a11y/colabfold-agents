// Exercise the two additional FP32-output readers of a staged vector.
// Only the branch predicates and the reader kernels come from the archived header.
enum Kind { FLOAT_ROW, FLOAT_LINEAR, HALF4, EIGHT };
struct Case {
    const char *name;
    int samples,width,dense;
    bool aggr16, stepFuse, split;
    Kind expected;
};

static Kind selectKind(const Case& c, size_t qRows, size_t q1) {
    const bool aggr16=c.aggr16, stepFuse=c.stepFuse, ATOM_HALF=true;
    const int C=128, NS=c.samples, ATOM_S0=0, ATOM_S1=int(c.split);
    struct { int perToken; } o{c.width};
    struct { int dense; } sh{c.dense};
    // OUTER
    if (useAggr16) {
        // INNER
            return EIGHT;
        }
        return HALF4;
    }
    // FP32
        return FLOAT_ROW;
    }
    return FLOAT_LINEAR;
}

// Poison, no write, or valid staging. The saved scratch for the no-write case
// is initialized with a valid first slice before capture, not a NaN.
enum Mode { NORMAL, POISON, HOLD, WINDOW };
__global__ void stage(const int* absolute, const float* table, float* staged, int stride, int mode) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=stride || mode==HOLD)return;
    const int s=*absolute;
    const int source = mode==WINDOW ? (s-1)%4 : s;
    staged[i]=mode==POISON ? __int_as_float(0x7fc00000) : table[source*stride+i];
}

static void run(Case c) {
    constexpr int n=5, levels=17;
    const int q1=n*c.dense, batch=c.samples, width=c.width;
    const int stride=n*width, rows=n*batch;
    const Kind kind=selectKind(c,batch*q1,q1);
    GUARANTEE(kind==c.expected && kind!=EIGHT);
    const int elements=batch*q1*width;
    Buffer<float> table(levels*stride),scratch(stride),out(rows*width),weights(elements);
    Buffer<half> narrow(elements);
    Buffer<int> index(q1),absolute(1);
    Buffer<float> present(q1),valid(q1);
    table.fill([&](size_t i){return value(i/stride,(i/width)%n,i%width);});
    index.fill([&](size_t i){return int(q1-i-1);});
    present.fill([&](size_t i){int t=i/c.dense,j=i%c.dense;return float(t && j<(1<<(t-1)));});
    valid.fill([](size_t i){return float(i%5!=0);});
    weights.fill([](size_t i){return component(i);});
    narrow.fill([](size_t i){return __float2half_rn(component(i));});
    std::vector<float> offset(rows*width);
    for (int token=0;token<rows;token++) {
        int t=token%n,k=token/n,count=t ? 1<<(t-1) : 0;
        for (int x=0;x<width;x++) {
            float acc=0;
            for(int j=0;j<count;j++) {
                int i=t*c.dense+j;
                if(i%5)acc+=std::max(0.f,component(((k+1)*q1-i-1)*width+x));
            }
            offset[token*width+x]=count ? acc/count : 0.f;
        }
    }
    CK(cudaDeviceSynchronize());
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    const unsigned threads=kind==FLOAT_LINEAR ? 256u : (unsigned)width/4;
    const size_t work=(width%4) ? size_t(rows)*width : size_t(rows)*(width/4);
    const unsigned blocks=kind==FLOAT_LINEAR ? unsigned((work+255)/256) : (unsigned)rows;
    for(int mode:{NORMAL,POISON,HOLD,WINDOW}) {
        scratch.fill([&](size_t i){return value(0,i/width,i%width);});
        CK(cudaDeviceSynchronize());
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        stage<<<(stride+255)/256,256,0,stream>>>(absolute.p,table.p,scratch.p,stride,mode);
        CK(cudaPeekAtLastError());
        if(kind==HALF4){
            aggregateGatherHK<<<blocks,threads,0,stream>>>(narrow.p,index.p,valid.p,present.p,
                                                           out.p,n,c.dense,width,q1,scratch.p);
        } else {
            aggregateGatherK<<<blocks,threads,0,stream>>>(weights.p,index.p,valid.p,present.p,
                                                          out.p,rows,n,c.dense,width,q1,scratch.p);
        }
        CK(cudaPeekAtLastError());
        CK(cudaStreamEndCapture(stream,&graph));
        size_t num=0;
        CK(cudaGraphGetNodes(graph,nullptr,&num));
        GUARANTEE(num==2);
        CK(cudaGraphInstantiate(&executable,graph,0));
        for(int s=1;s<levels;s++){
            absolute.put(&s);
            out.clear();
            CK(cudaDeviceSynchronize());
            CK(cudaGraphLaunch(executable,stream));
            CK(cudaStreamSynchronize(stream));
            auto result=out.get();
            scratch.guards();absolute.guards();
            int used=mode==HOLD ? 0 : mode==WINDOW ? (s-1)%4 : s;
            int equal=0,nan=0,checked=0;
            for(int i=0;i<rows*width;i++) {
                int t=(i/width)%n,x=i%width;
                float ref=offset[i]+value(s,t,x);
                float source=offset[i]+value(used,t,x);
                unsigned bits;
                memcpy(&bits,&result[i],4);
                bool isnanBits=(bits&0x7fffffff)>0x7f800000;
                equal+=result[i]==ref;
                nan+=isnanBits;
                checked+=mode==POISON ? isnanBits : result[i]==source;
            }
            GUARANTEE(checked==rows*width);
            GUARANTEE(equal==(mode==NORMAL?rows*width:0));
            GUARANTEE(nan==(mode==POISON?rows*width:0));
            unsigned bits;
            memcpy(&bits,&result[0],4);
            printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%08x\n",c.name,int(kind),c.aggr16,c.stepFuse,
                   width,c.dense,batch,mode,s,rows*width,equal,nan,checked,bits);
        }
        CK(cudaGraphExecDestroy(executable));
        CK(cudaGraphDestroy(graph));
    }
    CK(cudaStreamDestroy(stream));
    table.guards();weights.guards();narrow.guards();index.guards();present.guards();valid.guards();
}

int main(){
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop,0));
    GUARANTEE(prop.major==8 && prop.minor==6);
    puts("case,kind,aggr16,step,width,dense,batch,mode,level,words,current,nan,observed,first_bits");
    run({"off",5,768,8,0,1,0,FLOAT_ROW});
    run({"partial",1,768,8,1,1,1,FLOAT_ROW});
    run({"dense33",5,768,33,1,1,0,HALF4});
    run({"stepoff",5,768,8,1,0,0,HALF4});
    run({"width764",5,764,8,1,1,0,HALF4});
    run({"scalar",5,767,8,1,1,0,FLOAT_LINEAR});
    run({"wide",1,4100,8,1,1,0,FLOAT_LINEAR});
    // Confirm the normal 768-wide case still passes through the earlier readers.
    GUARANTEE(selectKind({"hk8",5,768,32,1,1,0,EIGHT},5*5*32,5*32)==EIGHT);
}

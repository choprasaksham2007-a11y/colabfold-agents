#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <utility>
#include <string>
#ifdef __CUDACC__
// Never invoked. The split caller must retain this device image across relinks.
extern "C" __global__ void policy_independent_canary(unsigned *dst) {
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    dst[k]=k+17;
}
#endif
// GETTERS
bool eight;
bool fp8TriHopper(){return eight;}
// POLICY
struct {int spKey;} GATE_OUT;
struct {int tailHB;} psSel;
static int diag(int key) {
    GATE_OUT.spKey=key;
    // DIAGONAL
    return psSel.tailHB;
}
static std::pair<int,bool> choose(int lastPass,int pass,int variant) {
    int spHi=0;
    const int spMode=spModeEnv();
    const std::pair<int,int> cr{2,6};
    const int hiEff=variant==1 ? std::min(6,lastPass+1) : 0;
    const bool wantC=pass>=cr.first && pass<hiEff;
    const bool spEligible=variant!=2;
    const bool wantTK=variant==3;
    const bool spPassesSet=spPassesSetEnv();
    const int spPassesCfg=spPassesEnv();
    // CHOICE
    return {spHi,wantSp};
}
static void put(std::int64_t v){
    if(std::fwrite(&v,sizeof(v),1,stdout)!=1)std::abort();
}
namespace lfmath {
    bool approx;
    inline bool allowApprox2(){return approx;}
}
namespace fl90 {
    bool CONF_LAST_BLOCK,PV_HACC_OFF,PV_HACC_HOLD;
    struct {int spKey; bool sparseOk;} GATE_OUT;
    // PARENT GETTERS
}
static void evaluate(const std::string &pre,bool tr){
    // PARENT
    put(fl90::GATE_OUT.spKey);
    put(fl90::GATE_OUT.sparseOk);
}
static void parent(const std::string &pre,bool tr,int flags){
    lfmath::approx=flags & 1;
    fl90::CONF_LAST_BLOCK=flags & 2;
    fl90::PV_HACC_OFF=flags & 4;
    fl90::PV_HACC_HOLD=flags & 8;
    evaluate(pre,tr);
}
static void scoped(){
    const int nb=4;
    // SCOPE
    for(int k=0;k<nb;k++){
        // MARK
        put(fl90::CONF_LAST_BLOCK);
        for(bool tr:{false,true})evaluate("confidence.blocks."+std::to_string(k),tr);
    }
}
static void consecutive(bool initial){
    lfmath::approx=true;
    fl90::CONF_LAST_BLOCK=initial;
    fl90::PV_HACC_OFF=fl90::PV_HACC_HOLD=false;
    for(int job=0;job<2;job++){
        // No reset here. The second visit checks the preceding scope's destructor.
        for(bool tr:{false,true})evaluate("trunk.pairformerBlocks.2",tr);
        scoped();
    }
    put(fl90::CONF_LAST_BLOCK);
}
namespace fl90 {
    // SELECTOR GLOBALS
    static void spSlotBase(){} // Skip pool allocation in the host fixture.
    // SELECTOR RESET
    static void action(bool &selected){
        struct {int heads;} pIn{4};
        auto lfExit=[](int){std::abort();};
        // SELECTOR BODY
        selected=true;
    }
}
static void warm(int inject){
    // One eligible key. Three passes in each of two jobs on the calling thread.
    eight=true;
    lfmath::approx=true;
    fl90::CONF_LAST_BLOCK=fl90::PV_HACC_OFF=fl90::PV_HACC_HOLD=false;
    int prior=0;
    for(int job=0;job<2;job++){
        const bool chosen=fl90::SP_CHOSEN[4];
        // FOLD RESET
        // JOB INDEX
        if(job && (inject&1))spPassIdx=prior;
        if(job && (inject&2))fl90::SP_CHOSEN[4]=chosen;
        put(spPassIdx);
        put(fl90::SP_CHOSEN[4]);
        for(int pass=0;pass<3;pass++){
            const auto decision=choose(3,pass,0);
            const bool wantSp=decision.second;
            const int spHi=decision.first;
            if(!wantSp)std::abort();
            bool wantSpReuse=false,wantSpSel=true;
            int remSpSel=0;
            // SELECTOR PASS
            fl90::SPARSE_PASS=wantSp;
            fl90::spPassReset();
            evaluate("trunk.pairformerBlocks.2",false);
            if(!fl90::GATE_OUT.sparseOk || fl90::GATE_OUT.spKey!=4)std::abort();
            bool selected=false;
            fl90::action(selected);
            put(wantSpSel);put(remSpSel);put(selected);
            // NEXT PASS
        }
        prior=spPassIdx;
    }
}
int main(){
    for(int slot:{-1,0,95,96,97,102,103,104,111,112})put(diag(slot));
    for(bool f:{false,true}){
        eight=f;
        for(int last:{0,1,2,3,4,5,6,7,8,9,10,11,12,19,30,31,32}){
            for(int v=0;v<4;v++){
                long long active=0;
                int hi=-1;
                for(int j=0;j<=last;j++) {
                    const auto result=choose(last,j,v);
                    if(j && result.first!=hi)std::abort();
                    hi=result.first;
                    if(result.second)active|=1ll<<j;
                }
                put(hi);put(active);
            }
        }
    }
    for(const char* name:{"confidence.blocks.0","confidence.blocks.3.s","confidence.blocks.4",
                          "trunk.pairformerBlocks.0","trunk.pairformerBlocks.2","trunk.pairformerBlocks.55",
                          "trunk.pairformerBlocks.56","trunk.msaBlocks.0","trunk.msaBlocks.7",
                          "trunk.msaBlocks.8","invalid"})
        for(bool reverse:{false,true})
            for(int flags=0;flags<16;flags++)parent(name,reverse,flags);
    if(spModeEnv()==2 && !spPassesSetEnv() && fl90::spReuse())
        for(int mutation=0;mutation<4;mutation++)warm(mutation);
    for(bool saved:{false,true})consecutive(saved);
}

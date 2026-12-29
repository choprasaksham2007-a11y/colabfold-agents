// Forward reference for this fixed test matrix. Advance one explicit slot at a time.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

struct Trial {
    int b,rows,late,trim,skip,partial,fault,rep;
    int current=1;
    int wrong=0;
    void run(){
        const int head = rows <= 1500 ? 91 : 91%4 + 8;
        auto advance=[&](int limit, int width){
            while(current<limit){
                std::array<int,4> ring{};
                for(int i=0;i<width;i++)ring[i]=current+i;
                for(int j=0;j<width;j++){
                    int slot = fault && width==4 ? current&3 : j;
                    const int tag=ring.at(slot);
                    if(tag!=current)++wrong;
                    std::printf("93,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                            b,rows,late,trim,skip,partial,fault,rep,
                            current,head,limit,width,slot,tag,current,current);
                    ++current;
                }
            }
            assert(current==limit);
        };
        advance(1+head,1);
        std::vector<int> ends{92,b-1,200};
        if(late!=201)ends.push_back(late-1);
        if(trim!=201){
            // The only trim trial starts at 119. The next one-based boundary
            // leaving complete groups of four up to 201 is 121.
            assert(trim==119 && late==201);
            ends.push_back(120);
        }
        std::sort(ends.begin(),ends.end());
        for(int end:ends){
            int singles=(end-current)%4;
            advance(current+singles,1);
            advance(end,4);
        }
        assert(current==200);
        if(!fault)assert(wrong==0);
        if(fault && late!=201)assert(wrong==64);
        if(fault && trim!=201)assert(wrong==(b==160?36:0));
        if(fault && trim==201 && late==201){
            int expected = (b-1)%4 ? 4*((b-93)/4) : 0;
            assert(wrong==expected);
        }
    }
};

int main(){
    std::puts("a,b,rows,late,trim,skip,partial,fault,rep,s,head,stop,width,slot,tag,noise,projection");
    int trials=0, errors=0;
    for(int end=97;end<198;++end){
        const bool focus=end==160 || end==161;
        for(int n:{1500,1505})
            for(int cut=0;cut<(focus?3:1);cut++)
                for(int options=focus?0:3;options<4;options++)
                    for(int which=0;which<4;which++){
                        Trial t{end,n,cut==1?158:201,cut==2?119:201,
                                options/2,options%2,which/2,which%2};
                        t.run();
                        errors+=t.wrong;
                        trials++;
                    }
    }
    std::fprintf(stderr,"%d series, %d wrong tags across injected faults\n",trials,errors);
    return std::ferror(stdout)?1:0;
}

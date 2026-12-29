/* Independent CPU reference. Simulate bodies in increasing order, refill an explicit
   four-element array, then emit the expected log with and without the faults. */
#include <array>
#include <string>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <cassert>
#include <algorithm>
using U=unsigned long long;
int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1]).size()!=1 || argv[1][0]<'0' || argv[1][0]>'2')return 2;
    const int fault=argv[1][0]-'0';
    std::cout << "steps,head,width,mode,bridge,request,rep,s,shadow,ready,noise,a,b,offset0,offset1,h,r,scale,error\n";
    for(int steps:{2,3,15,16,17,18,19,20,31,32,33,199,200,201}){
        const int remaining=steps-1;
        const bool four=remaining>=16;
        const int singletons=four?8+(remaining&3):remaining;
        std::vector<int> widths(singletons,1);
        for(int done=singletons;done<remaining;done+=4)widths.push_back(4);
        for(int kind=0;kind<3;kind++) for(int partial=0;partial<2;partial++)
        for(int skip=0;skip<2;skip++)for(int r=0;r<2;r++){
            std::array<int,4> slots{};
            int s=1,shadow=r?-37001:0,ready=0;
            for(int w:widths){
                for(int i=0;i<w;i++)slots[i]=s+i;
                for(int i=0;i<w;++i,++s){
                    if(partial)shadow=s;
                    int row=kind==1?s:0;
                    int payload=0;
                    if(kind==2){
                        row=(fault==1 && w>1)?s%4:i;
                        payload=slots.at(row);
                    }
                    const int absent=skip && (kind!=0 || fault==2);
                    std::cout<<steps<<','<<(four?singletons:0)<<','<<(four?4:1)<<','<<kind<<','
                             <<partial<<','<<skip<<','<<r<<','<<s<<','<<shadow<<','<<ready<<','
                             <<s<<','<<(absent?-37001:301+s)<<','<<s<<','
                             <<(U(row)*((2ull<<32)+117))<<','<<(U(row)*((1ull<<32)+733))<<','
                             <<payload<<','<<payload<<','<<payload<<','<<(absent && kind==0)<<'\n';
                    ready=partial;
                }
            }
            assert(s==steps);
        }
    }
}

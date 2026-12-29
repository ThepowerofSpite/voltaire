#include "kv_pages.hpp"
#include <cassert>
#include <cstdio>
int main(){
    using namespace vfkv;
    assert(grant(0,1048576)==0 && grant(8128,1048576)==8192);
    assert(grant(8129,1048576)==16384 && grant(1048576,1048576)==1048576);
    Plan layout{1024,64,{}};
    int demand[lanes]{};
    layout.add(0,0,16); // warm ring
    layout.add(0,16,144,4);
    layout.add(1,160,192,16,4);
    layout.add(2,983,41,1);
    for(int a : {0,1,8,32,100}) for(int b : {0,4,8,12,100}) for(int c : {0,1,40,50}){
        demand[0]=a; demand[1]=b; demand[2]=c;
        auto mask=layout.pages(demand);
        for(int i=0;i<16;i++){
            bool expected=i==0;
            for(int j=i*64;j<(i+1)*64;++j)
                expected|=(j>=16&&j<16+std::min(144,4*a)) ||
                    (j>=160&&j<160+std::min(192,16*((b+3)/4))) || (j>=983&&j<983+c);
            assert(bool(mask[i])==expected);
        }
    }
    try {layout.add(1,1000,25);assert(false);} catch(const std::out_of_range&){}
    puts("KV page ranges PASS");
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

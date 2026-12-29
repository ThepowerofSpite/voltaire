#pragma once
// Isolated opt-in integration point, after gdn.cuh and before namespace vf.
// No PLE, projection, convolution, gating, MTP or state layout changes.
#if defined(VF_TP) && defined(VF_SPLIT_GDN)
#include "variants.cuh"
namespace vfgdn {
constexpr int choice(int b,int t) {
    if(b==1 && (t==256 || t==512))return 29;
    if(b==4 && (t==64 || t==128))return 23;
    if(b==8 && (t==32 || t==64))return 27;
    return 0;
}
inline bool launch(int enabled,int b,int t,const float* z,const float* gb,
                   vf::Recurrent rec,float* y,cudaStream_t stream) {
    if(!enabled)return false;
    switch(choice(b,t)) {
        case 29: prompt<4,32,1,2,true><<<dim3(vh*32,b),128,0,stream>>>(t,nullptr,z,gb,rec,y);break;
        case 23: prompt<16,8,1,1,false><<<dim3(vh*8,b),128,0,stream>>>(t,nullptr,z,gb,rec,y);break;
        case 27: prompt<32,8,2,1,false><<<dim3(vh*4,b),128,0,stream>>>(t,nullptr,z,gb,rec,y);break;
        default:return false;
    }
    vf::check(cudaPeekAtLastError(),"GDN prompt split");
    return true;
}
} // namespace vfgdn
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

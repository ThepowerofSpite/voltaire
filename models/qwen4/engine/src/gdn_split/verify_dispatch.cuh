#pragma once
// Optional TP2 verifier only. Include at global scope after gdn.cuh.
// Keep the original save_tail launch after this helper in all cases.
#if defined(VF_TP) && defined(VF_LOOKAHEAD8) && defined(VF_VERIFY_GDN)
#include "verify.cuh"
namespace vfgdn {
constexpr int verify_choice(int b,int t) {
    if(t!=4 && t!=7 && t!=8)return 0;
    if(b==1)return 33;
    if(b==4)return 23;
    if(b==8)return 21;
    return 0;
}
inline bool launch_verify(int enabled,int b,int t,const int* pending,
                          const float* z,const float* gb,vf::Recurrent rec,
                          float* y,cudaStream_t stream) {
    if(!enabled || !pending)return false;
    switch(verify_choice(b,t)) {
        case 33: verify<8,16,1,1,true><<<dim3(vh*16,b),128,0,stream>>>(t,pending,z,gb,rec,y);break;
        case 23: verify<16,8,1,1,false><<<dim3(vh*8,b),128,0,stream>>>(t,pending,z,gb,rec,y);break;
        case 21: verify<16,16,2,2,false><<<dim3(vh*8,b),128,0,stream>>>(t,pending,z,gb,rec,y);break;
        default:return false;
    }
    vf::check(cudaPeekAtLastError(),"GDN speculative verifier");
    return true;
}
} // namespace vfgdn
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

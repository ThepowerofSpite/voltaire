#pragma once
// Frozen after ntail-a/b, before the live shrinking replay.
// The caller applies eligible(active,width,n) inside TP2 W7 target verification
// with mask 3 and group mode 2. Other scopes retain their existing guards.
#include "../prefill/combined.cuh"
#include "guard.hpp"
namespace vfexpert { namespace tail {
static_assert(direct_iq3_s==1021&&direct_iq3_xxs==1018);
inline void measured(cudaStream_t s,int n,const float* x,const int* ids,const void* gate,
                     int tg,const void* up,int tu,const void* down,int td,float* out,void* scratch) {
#define TAIL_ARGS s,n,x,ids,gate,tg,up,tu,down,td,out,scratch
    switch(action(n,tg,tu,td)) {
        case 2: mask3::launch(TAIL_ARGS,7);return;
        case 1: combined::launch(TAIL_ARGS,2);return;
        default:tplaunch(TAIL_ARGS);
    }
#undef TAIL_ARGS
}
} } // namespace vfexpert::tail
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

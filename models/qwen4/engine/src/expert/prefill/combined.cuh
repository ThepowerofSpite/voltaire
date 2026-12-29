#pragma once
// Optional TP2 comparison only. No increase to tp_scratch_bytes.
// Build with VFE_DP_SCATTER defined before any tpstripe headers.
#ifndef VFE_DP_SCATTER
#error "Enable VFE_DP_SCATTER before including the combined TP2 experiment"
#endif
#include "../tpstripe/batch.cuh"
#include "exchange.cuh"
#include "fallback.cuh"
namespace vfexpert { namespace combined {
constexpr int history_words=1;
inline size_t scratch_bytes(int n){return tp_scratch_bytes(n);}
inline void launch(cudaStream_t s,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,
                   int mode,int* =nullptr) {
#define VFE_ARGS s,n,x,ids,gate,tg,up,tu,down,td,out,scratch
    if(mode<0||mode>6)detail::invalid("combined control mode");
    if(!mode||n<=16) {tplaunch(VFE_ARGS);return;}
    if(tg==29&&tu==29&&mode!=1) {
        ternary::launch(VFE_ARGS,mode==3?3:4);
        return;
    }
    if(mode==6){tplaunch(VFE_ARGS);return;}
    if(n>=128)exchange::launch(VFE_ARGS,mode==4?2:mode==5?4:5);
    else if(mode==5)mask3::launch(VFE_ARGS,6);
    else batch::launch(VFE_ARGS,mode==4?4:9);
#undef VFE_ARGS
}
} } // namespace vfexpert::combined
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
#include "qsa_short.cuh"
#include "static_dense.hpp"
#ifndef VFQSA_F32
#include "static_kernels.cuh"
namespace vfstatic {
template<int L>
inline void fused(vfqsa::detail::State m,int heads,int bound,cudaStream_t stream) {
    vfqsa::detail::fixed::dense_tile<L><<<dim3(m.p.S,heads),256,0,stream>>>(m,bound);
    if (m.p.S>1)
        vfqsa::detail::fixed::dense_finish<L><<<dim3(heads,8),256,0,stream>>>(m,bound);
}
// All layers, including prefill and draft, must use the same bounded capacity.
// tile=-1 keeps the standard QK/normalize/PV association. tile=0 chooses a
// fused implementation. Larger actual lengths than the fused bound give NaN.
inline cudaError_t launch_at(Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,
        int B,int T,int C,cudaStream_t stream,int H=2,int first_slot=0,int num_slots=0,
        int max_visible=0,int tile=0) {
    namespace q=vfqsa::detail;
    if (!max_visible) max_visible=C;
    if (!q::valid(B,T,C,H) || C>max_dense || !x.qg || !x.k || !x.v || !w.q || !w.k ||
        !out || !positions || !cache || !scratch || max_visible<T || max_visible>C ||
        (reinterpret_cast<std::uintptr_t>(cache)&15u) ||
        (reinterpret_cast<std::uintptr_t>(scratch)&15u)) return cudaErrorInvalidValue;
    if (!tile) {
        int heads=(B*T>q::chunk ? q::chunk : B*T)*H;
        tile=T<=2 ? q::tile_for(heads,max_visible,64) :
             max_visible<=64 ? 64 : max_visible<=1024 ? 128 : 256;
        if (!layout(B,T,C,H,first_slot,num_slots,max_visible,tile).p.cache) tile=256;
    }
    auto z=layout(B,T,C,H,first_slot,num_slots,max_visible,tile);
    if (!z.p.cache) return cudaErrorInvalidValue;
    x.iq=x.ik=w.iq=w.ik=nullptr;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    const auto& p=z.p;
    for (int first=0;first<B*T;first+=p.R) {
        int rows=B*T-first<p.R ? B*T-first : p.R;
        int heads=rows*H;
        m.first=first;
        // At H=1 the highest possible warp ID is 11, at H=2 it is 19.
        // Both precede the first index-key warp 9H+4. Extra query-side
        // warps exit on x.iq==nullptr, and no stash kernel is needed.
        q::prepare<<<dim3((9*H+3)/4,rows),128,0,stream>>>(m);
        if (tile==-1) {
            int qw=heads>=16 ? 1 : 2;
            q::qk<<<dim3((C+qw*32-1)/(qw*32),heads),32*qw,0,stream>>>(m);
            q::normalize<<<heads*8,256,0,stream>>>(m);
            q::pv<<<dim3(2,p.S,heads),128,0,stream>>>(m);
            q::finish<<<dim3(heads,8),256,0,stream>>>(m);
        } else if (tile==32) fused<32>(m,heads,z.bound,stream);
        else if (tile==64) fused<64>(m,heads,z.bound,stream);
        else if (tile==128) fused<128>(m,heads,z.bound,stream);
        else fused<256>(m,heads,z.bound,stream);
    }
    return cudaPeekAtLastError();
}
} // namespace vfstatic
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

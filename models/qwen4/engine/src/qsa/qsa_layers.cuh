#pragma once
// Layer-aware cache policy for the native engine. The per-layer physical
// ranges may differ. Read total_bytes() before carving cache slices.
#include "qsa_layers.hpp"
#include "prefill.cuh"
#ifndef VFQSA_F32
#include "layer_kernels.cuh"
namespace vflayer {
namespace detail {
namespace wire=vfcache::wire;
using vfqsa::detail::State;
using vfcache::wire::Address;
template<int KB,int order> inline void symmetric(State m,Address a,int width,cudaStream_t stream) {
    const auto& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        const int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R;
        const int heads=rows*p.H,qw=heads>=16 ? 1 : 2;
        wire::append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
        wire::tier::evict<KB><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        vfprefill::index(m,rows,width,stream);
        wire::partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
        wire::tier::logits<KB,order><<<dim3((65+qw-1)/qw,heads),32*qw,0,stream>>>(m,a);
        vfqsa::detail::normalize<<<heads*8,256,0,stream>>>(m);
        wire::tier::values<KB,order><<<dim3(2,p.S,heads),128,0,stream>>>(m,a);
        wire::combine<<<dim3(heads,8),256,0,stream>>>(m);
    }
    if (p.T>vfqsa::detail::ring-3) vfqsa::detail::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
} // namespace detail

inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,bool fast=false) {
    auto z=vflayer::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !vfcache::wire::supported(x,w,out,positions,cache,scratch,false))
        return cudaErrorInvalidValue;
    if (!z.cold) cfg.bits=16;
    if (cfg.bits!=44 && cfg.bits!=88) {
        if (!fast) return vfcache::launch_config(cfg,x,w,out,positions,cache,scratch,B,T,C,stream,
                                                H,first_slot,num_slots);
        return vfprefill::launch(cfg,x,w,out,positions,cache,scratch,B,T,C,stream,H,first_slot,
                                 num_slots,8,z.cold ? 3 : 1,4);
    }
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=vfcache::wire::address(z,cache);
    if (fast) {
        if (z.kbits==4) detail::symmetric<4,3>(m,a,8,stream);
        else detail::symmetric<8,3>(m,a,8,stream);
    } else {
        if (z.kbits==4) detail::symmetric<4,0>(m,a,32,stream);
        else detail::symmetric<8,0>(m,a,32,stream);
    }
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0) {
    auto& p=settings();
    return vflayer::launch_config(vflayer::select(p,layer),x,w,out,positions,cache,scratch,
                                  B,T,C,stream,H,first_slot,num_slots,p.fast!=0);
}
inline cudaError_t launch(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2) {
    return vflayer::launch_at(layer,x,w,out,positions,cache,scratch,B,T,C,stream,H,0,B);
}
inline cudaError_t short_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int max_visible=2048,int tile=0) {
    namespace wire=vfcache::wire;
    if (cfg.bits!=44 && cfg.bits!=88)
        return vfcache::short_config(cfg,x,w,out,positions,cache,scratch,B,T,C,stream,H,
                                      first_slot,num_slots,max_visible,tile);
    auto z=vflayer::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,true) || T>2 ||
        max_visible<T || max_visible>2048) return cudaErrorInvalidValue;
    if (!z.cold) return vfqsa::launch_short(x,w,out,positions,cache,scratch,B,T,C,stream,H,
                                            first_slot,num_slots,max_visible,tile);
    if (max_visible>C) max_visible=C;
    if (max_visible>cfg.first+cfg.tail) return cudaErrorInvalidValue;
    int rows=B*T,heads=rows*H;
    if (tile==0) tile=vfqsa::detail::tile_for(heads,max_visible,z.p.S);
    if ((tile!=32 && tile!=64 && tile!=128 && tile!=256) || tile*z.p.S<max_visible)
        return cudaErrorInvalidValue;
    x.iq=nullptr;
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    wire::append<<<dim3((9*H+9)/4,rows),128,0,stream>>>(m,a);
    m.p.G=z.hot;
    if (tile==32) vfqsa::detail::dense_run<32>(m,max_visible,stream);
    else if (tile==64) vfqsa::detail::dense_run<64>(m,max_visible,stream);
    else if (tile==128) vfqsa::detail::dense_run<128>(m,max_visible,stream);
    else vfqsa::detail::dense_run<256>(m,max_visible,stream);
    return cudaPeekAtLastError();
}
inline cudaError_t launch_short(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int max_visible=2048,int tile=0) {
    return vflayer::short_config(vflayer::select(settings(),layer),x,w,out,positions,cache,scratch,
                                 B,T,C,stream,H,first_slot,num_slots,max_visible,tile);
}
} // namespace vflayer
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// A schedule-only alternative to qsa_fused.cuh for W=2 through 4.
// A shared index key is consumed by several FP32 dot-product trees.
#include "qsa_fused.cuh"
#include "temporal.cuh"
#ifndef VFQSA_F32
namespace vftemporal {
namespace wire=vfcache::wire;
namespace q=vfqsa::detail;
using vfcache::Config;
using vfcache::Proj;
using vfcache::Norms;
inline int algorithm(int B,int T,int C) {
    if (T<2 || T>4 || C<65536) return 0;
    return (B==1 ? 160 : 80)+(T==3 ? 3 : 2);
}
template<int mode> inline void run(State m,wire::Address a,int width,int alg,cudaStream_t stream) {
    const auto& p=m.p;
    const int rows=p.B*p.T,heads=rows*p.H;
    if constexpr (mode==16) {
        q::prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
    } else {
        wire::append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
        if constexpr (mode==44 || mode==88)
            wire::tier::evict<mode/11><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        else wire::evict<mode/10><<<dim3(p.H,rows),256,0,stream>>>(m,a);
    }
    vftemporal::index(m,alg,stream);
    if constexpr (mode!=16) wire::partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
    dim3 grid(p.S,heads);
    if (width==64) wire::fused::tile<mode,64><<<grid,256,0,stream>>>(m,a);
    else if (width==128) wire::fused::tile<mode,128><<<grid,256,0,stream>>>(m,a);
    else wire::fused::tile<mode,256><<<grid,256,0,stream>>>(m,a);
    wire::fused::finish<(mode!=16)><<<dim3(heads,8),256,0,stream>>>(m,width/4);
}
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int tile=256,int alg=-1) {
    if (alg<0) alg=algorithm(B,T,C);
    if (!alg) return vffused::launch_config(cfg,x,w,out,positions,cache,scratch,B,T,C,
                                            stream,H,first_slot,num_slots,tile);
    auto z=vffused::layout(cfg,B,T,C,H,first_slot,num_slots,tile);
    if (!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false) ||
        !allowed(alg,T) || z.p.R!=B*T || T>q::ring-3) return cudaErrorInvalidValue;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if (!z.cold) vftemporal::run<16>(m,a,tile,alg,stream);
    else if (cfg.bits==44) vftemporal::run<44>(m,a,tile,alg,stream);
    else if (cfg.bits==66 || cfg.bits==6) vftemporal::run<66>(m,a,tile,alg,stream);
    else if (cfg.bits==86) vftemporal::run<86>(m,a,tile,alg,stream);
    else if (cfg.bits==88) vftemporal::run<88>(m,a,tile,alg,stream);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int tile=256,int alg=-1) {
    return vftemporal::launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,
            cache,scratch,B,T,C,stream,H,first_slot,num_slots,tile,alg);
}
} // namespace vftemporal
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

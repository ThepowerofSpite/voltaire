#pragma once
// Long-context shared index scoring for prefill with T divisible by 2 or 4.
#include "qsa_layers.cuh"
#ifndef VFQSA_F32
#include "shared_score.cuh"
namespace vfshared {
namespace wire=vfcache::wire;
namespace q=vfqsa::detail;
using vfcache::Config;
using vfcache::Proj;
using vfcache::Norms;
template<int W,int Q> inline void dispatch(State m,int rows,cudaStream_t stream) {
    int y=rows/Q,keys=128/W;
    int blocks=(m.p.G+keys-1)/keys;
    if (blocks>2048/y) blocks=2048/y;
    score<W,Q><<<dim3(blocks,y),128,0,stream>>>(m);
}
inline void index(State m,int rows,int alg,cudaStream_t stream) {
    if (m.p.C<2052) return;
    switch (alg) {
        case 82:dispatch<8,2>(m,rows,stream);break;
        case 162:dispatch<16,2>(m,rows,stream);break;
        case 164:dispatch<16,4>(m,rows,stream);break;
    }
    q::cutoff<<<rows,256,0,stream>>>(m);
    q::mark<<<dim3((m.p.G+255)/256,rows),256,0,stream>>>(m);
    q::finish_ids<<<rows,256,0,stream>>>(m);
}
template<int mode> inline void run(State m,wire::Address a,int alg,cudaStream_t stream) {
    const auto& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        const int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R,heads=rows*p.H;
        if constexpr (mode==16) {
            q::prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
        } else {
            wire::append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
            if constexpr (mode==44 || mode==88)
                wire::tier::evict<mode/11><<<dim3(p.H,rows),256,0,stream>>>(m,a);
            else wire::evict<mode/10><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        }
        vfshared::index(m,rows,alg,stream);
        if constexpr (mode==44 || mode==88) {
            constexpr int KB=mode/11;
            wire::partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
            int qw=heads>=16 ? 1 : 2;
            wire::tier::logits<KB,3><<<dim3((65+qw-1)/qw,heads),32*qw,0,stream>>>(m,a);
            q::normalize<<<heads*8,256,0,stream>>>(m);
            wire::tier::values<KB,3><<<dim3(2,p.S,heads),128,0,stream>>>(m,a);
            wire::combine<<<dim3(heads,8),256,0,stream>>>(m);
        } else if constexpr (mode==16) {
            vfprefill::attention<16,1>(m,a,rows,4,stream);
        } else {
            vfprefill::attention<mode/10,3>(m,a,rows,4,stream);
        }
    }
    if (p.T>q::ring-3) q::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int alg=82) {
    if (!alg) return vflayer::launch_config(cfg,x,w,out,positions,cache,scratch,B,T,C,
                                             stream,H,first_slot,num_slots,true);
    auto z=vflayer::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false) ||
        (alg!=82 && alg!=162 && alg!=164) || T%(alg%10) || z.p.R%(alg%10))
        return cudaErrorInvalidValue;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if (!z.cold) vfshared::run<16>(m,a,alg,stream);
    else if (cfg.bits==44) vfshared::run<44>(m,a,alg,stream);
    else if (cfg.bits==66 || cfg.bits==6) vfshared::run<66>(m,a,alg,stream);
    else if (cfg.bits==86) vfshared::run<86>(m,a,alg,stream);
    else if (cfg.bits==88) vfshared::run<88>(m,a,alg,stream);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int alg=82) {
    return vfshared::launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,
            cache,scratch,B,T,C,stream,H,first_slot,num_slots,alg);
}
} // namespace vfshared
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

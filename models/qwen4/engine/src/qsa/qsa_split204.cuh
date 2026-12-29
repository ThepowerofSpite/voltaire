#pragma once
// Optional combination. Preserve the ordered TP2 split for unsupported shapes,
// verification, all consume phases, and the ordinary control algorithm.
#include "qsa_split.cuh"
#include "interval.cuh"
#ifndef VFQSA_F32
namespace vfdualgrid {
namespace q=vfqsa::detail;
namespace wire=vfcache::wire;
using vfcache::Config;
using vfcache::Norms;
using vfcache::Proj;
template<int mode> inline void owner(q::State m,wire::Address a,vfdualqsa::Partition p,int rank,
        unsigned* mailbox,cudaStream_t s,int alg) {
    for(int j=0;j<p.passes;j++) {
        m.first=p.first(rank,j);
        m.ids=mailbox+p.local(j)*q::top;
        vfchunk::prepare<mode>(m,a,p.rows,s);
        vfinterval::index(m,p.rows,alg,s);
        vfchunk::attention<mode>(m,a,p.rows,s);
    }
}
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t s,int first_slot,int num_slots,
        int tile,int rank,unsigned* mailbox,const unsigned* peer_mailbox,bool consume,
        unsigned* capture=nullptr,int alg=204) {
    auto p=vfdualqsa::parts(B,T,C,tile);
    if(tile || T!=64 || consume || C<32768 || !p.rows || !alg || alg==884)
        return vfdualqsa::launch_config(cfg,x,w,out,positions,cache,scratch,B,T,C,s,first_slot,num_slots,
                                       tile,rank,mailbox,peer_mailbox,consume,capture);
    if((alg!=204 && alg!=208) || unsigned(rank)>1 || !mailbox || !peer_mailbox || mailbox==peer_mailbox ||
       ((reinterpret_cast<std::uintptr_t>(mailbox)|reinterpret_cast<std::uintptr_t>(peer_mailbox))&15u))
        return cudaErrorInvalidValue;
    auto z=vflayer::layout(cfg,B,T,C,1,first_slot,num_slots);
    if(!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false))return cudaErrorInvalidValue;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if(!z.cold)owner<16>(m,a,p,rank,mailbox,s,alg);
    else if(cfg.bits==44)owner<44>(m,a,p,rank,mailbox,s,alg);
    else if(cfg.bits==66 || cfg.bits==6)owner<66>(m,a,p,rank,mailbox,s,alg);
    else if(cfg.bits==86)owner<86>(m,a,p,rank,mailbox,s,alg);
    else if(cfg.bits==88)owner<88>(m,a,p,rank,mailbox,s,alg);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t s,int first_slot,int num_slots,
        int tile,int rank,unsigned* mailbox,const unsigned* peer_mailbox,bool consume,int alg=204) {
    return launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,cache,scratch,
        B,T,C,s,first_slot,num_slots,tile,rank,mailbox,peer_mailbox,consume,nullptr,alg);
}
} // namespace vfdualgrid
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// TP2 selector sharing. No global state, spinning or peer atomics.
// The caller supplies two disjoint mailboxes, each stable through the next
// two-rank join. First submit produce for both devices, record events, then
// wait on each peer's event before submitting the consume phases.
#include "qsa_span.cuh"
#include "qsa_chunk.cuh"
#include "split_plan.hpp"
#ifndef VFQSA_F32
namespace vfdualqsa {
namespace q=vfqsa::detail;
namespace wire=vfcache::wire;
using vfcache::Config;
using vfcache::Proj;
using vfcache::Norms;
using q::State;
// Never touch an unselected short row. One CTA per row with 16-byte moves.
static __global__ void gather(State m,const unsigned* a,const unsigned* b,int split) {
    int r=blockIdx.x;
    if(q::length(m,r)/4<=q::top)return;
    auto src=r<split ? a+r*q::top : b+(r-split)*q::top;
    reinterpret_cast<uint4*>(m.ids+r*q::top)[threadIdx.x]=
        reinterpret_cast<const uint4*>(src)[threadIdx.x];
}
template<int mode> inline void prefill(State m,wire::Address a,Partition p,int rank,
        unsigned* mailbox,const unsigned* peer,bool consume,cudaStream_t s,unsigned* capture) {
    // All writes in one half touch whole sequences disjoint from the other
    // half. The raw-key ring is committed once after the second pass.
    if(consume)m.x.iq=nullptr;
    for(int j=0;j<p.passes;j++) {
        m.first=p.first(rank^int(consume),j);
        vfchunk::prepare<mode>(m,a,p.rows,s);
        if(!consume) {
            m.ids=mailbox+p.local(j)*q::top;
            vfblock::index(m,p.rows,884,s);
        } else {
            if(capture)m.ids=capture+m.first*q::top;
            auto remote=peer+p.local(j)*q::top;
            gather<<<p.rows,128,0,s>>>(m,remote,remote,p.rows);
        }
        vfchunk::attention<mode>(m,a,p.rows,s);
    }
    if(consume && m.p.T>q::ring-3)q::stash_tail<<<dim3(16,m.p.B),128,0,s>>>(m);
}
template<int mode> inline void verify(State m,wire::Address a,Partition p,int tile,int rank,
        unsigned* mailbox,const unsigned* peer,bool consume,cudaStream_t s,unsigned* capture) {
    int rows=p.half_rows*2;
    if(!consume) {
        vfchunk::prepare<mode>(m,a,rows,s);
        int off=rank*p.half_rows;
        m.first=off;
        m.iq+=off*512;
        m.score+=off*m.p.G;
        m.hist+=off*q::bins;
        m.cut+=off;
        m.mask+=off*m.p.words;
        m.ids=mailbox;
        int alg=vfspan::selector(m.p.B,m.p.T,m.p.C,m.p.H);
        if(!alg)alg=804+10*m.p.T;
        vfspan::index(m,p.half_rows,alg,s);
        return;
    }
    if(capture)m.ids=capture;
    gather<<<rows,128,0,s>>>(m,rank ? peer : mailbox,rank ? mailbox : peer,p.half_rows);
    if constexpr(mode!=16)wire::partition<<<(rows+63)/64,64,0,s>>>(m,a,rows);
    dim3 grid(m.p.S,rows*m.p.H);
    if(tile==64)wire::fused::tile<mode,64><<<grid,256,0,s>>>(m,a);
    else if(tile==128)wire::fused::tile<mode,128><<<grid,256,0,s>>>(m,a);
    else wire::fused::tile<mode,256><<<grid,256,0,s>>>(m,a);
    wire::fused::finish<(mode!=16)><<<dim3(rows*m.p.H,8),256,0,s>>>(m,tile/4);
}
template<int mode> inline void run(State m,wire::Address a,Partition p,int tile,int rank,
        unsigned* mailbox,const unsigned* peer,bool consume,cudaStream_t s,unsigned* capture) {
    if(tile)vfdualqsa::verify<mode>(m,a,p,tile,rank,mailbox,peer,consume,s,capture);
    else vfdualqsa::prefill<mode>(m,a,p,rank,mailbox,peer,consume,s,capture);
}
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int first_slot,int num_slots,
        int tile,int rank,unsigned* mailbox,const unsigned* peer_mailbox,bool consume,unsigned* capture=nullptr) {
    auto p=parts(B,T,C,tile);
    if(!p.rows || unsigned(rank)>1u || !mailbox || !peer_mailbox || mailbox==peer_mailbox ||
       ((reinterpret_cast<std::uintptr_t>(mailbox)|reinterpret_cast<std::uintptr_t>(peer_mailbox))&15u))
        return cudaErrorInvalidValue;
    auto z=tile ? vffused::layout(cfg,B,T,C,1,first_slot,num_slots,tile)
                : vflayer::layout(cfg,B,T,C,1,first_slot,num_slots);
    if(!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false))return cudaErrorInvalidValue;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if(!z.cold)run<16>(m,a,p,tile,rank,mailbox,peer_mailbox,consume,stream,capture);
    else if(cfg.bits==44)run<44>(m,a,p,tile,rank,mailbox,peer_mailbox,consume,stream,capture);
    else if(cfg.bits==66 || cfg.bits==6)run<66>(m,a,p,tile,rank,mailbox,peer_mailbox,consume,stream,capture);
    else if(cfg.bits==86)run<86>(m,a,p,tile,rank,mailbox,peer_mailbox,consume,stream,capture);
    else if(cfg.bits==88)run<88>(m,a,p,tile,rank,mailbox,peer_mailbox,consume,stream,capture);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int first_slot,int num_slots,
        int tile,int rank,unsigned* mailbox,const unsigned* peer_mailbox,bool consume) {
    return launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,cache,scratch,
        B,T,C,stream,first_slot,num_slots,tile,rank,mailbox,peer_mailbox,consume);
}
} // namespace vfdualqsa
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

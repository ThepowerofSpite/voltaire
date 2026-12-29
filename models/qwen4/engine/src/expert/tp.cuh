#pragma once
// One TP2 lane. The caller supplies physical raw GGUF rank-three slices,
// shared input activations and IDs. The output is the unsummed partial down.
// No collective, probability or shared expert runs in this interface.
#include "expert.cuh"
namespace vfexpert {
namespace detail {
constexpr int tp_blocks=256*2048;
template<class T,int K,bool fused>
static __global__ __launch_bounds__(threads) void tp_project(
        const void * weights,const void * gate,const Q8 * x,const int * ids,float * out) {
    constexpr int width=K==256 ? 8 : 32;
    constexpr int M=K==256 ? 2048 : 256;
    const int slot=blockIdx.y,expert=ids[slot];
    const int lane=threadIdx.x%width,row=blockIdx.x*(threads/width)+threadIdx.x/width;
    float u=0.f,a=0.f;
    if(unsigned(expert)<256u) {
        const int base=expert*2048+row*(K/256);
        const Q8 * y=x+(K==256 ? slot : slot/8)*(K/32);
#pragma unroll
        for(int i=lane;i<K/32;i+=width) {
            u+=partial<T,2>(weights,base+i/8,i&7,y[i]);
            if constexpr(fused) a+=partial<T,2>(gate,base+i/8,i&7,y[i]);
        }
        u=reduce<width>(u);
        if constexpr(fused) a=reduce<width>(a);
    }
    if(lane==0) {
        if constexpr(fused) u=silu_mul(a,u);
        out[slot*M+row]=u;
    }
}
template<class T,int K,bool fused>
static inline void tp_submit(dim3 grid,cudaStream_t s,const void * w,const void * gate,
                             const Q8 * x,const int * ids,float * out,const int * queue) {
#ifdef VFEXPERT_GROUP
    if constexpr(fused || K==256) {
        if(queue) {
            if constexpr(small_factor!=group_factor) {
                if(grid.y<=16*8) {
                    grid.y/=small_factor;
                    grouped<T,K,fused,small_factor,2><<<grid,threads,0,s>>>(w,gate,x,ids,out,queue);
                    return;
                }
            }
            grid.y/=group_factor;
            grouped<T,K,fused,group_factor,2><<<grid,threads,0,s>>>(w,gate,x,ids,out,queue);
            return;
        }
    }
#else
    (void)queue;
#endif
    tp_project<T,K,fused><<<grid,threads,0,s>>>(w,gate,x,ids,out);
}
template<int K,bool fused>
static inline void tp_dispatch(cudaStream_t s,int n,int t,const void * w,const void * gate,
                               const Q8 * x,const int * ids,float * out,const int * queue=nullptr) {
    const dim3 grid(K==256 ? 2048*8/threads : 256*32/threads,8*n);
#define VFE_TP(N,T) case N: tp_submit<T,K,fused>(grid,s,w,gate,x,ids,out,queue); break
    switch(t) {
        VFE_TP(10,block_q2_k);
        VFE_TP(11,block_q3_k);
        VFE_TP(12,block_q4_k);
        VFE_TP(13,block_q5_k);
        VFE_TP(14,block_q6_k);
        VFE_TP(16,block_iq2_xxs);
        VFE_TP(17,block_iq2_xs);
        VFE_TP(18,block_iq3_xxs);
        VFE_TP(21,block_iq3_s);
        VFE_TP(22,block_iq2_s);
        VFE_TP(23,block_iq4_xs);
        VFE_TP(29,block_iq1_m);
#ifdef VFEXPERT_TPDIRECT
        VFE_TP(direct_iq3_s,Direct);
#ifdef VFEXPERT_DIRECT2
        VFE_TP(direct_iq2,IQ2Direct);
#endif
#ifdef VFEXPERT_DIRECT3
        VFE_TP(direct_iq3_xxs,IQ3XXSDirect);
#endif
#endif
#ifdef VFEXPERT_COMPACT
        VFE_TP(2016,Compact<block_iq2_xxs>);
        VFE_TP(2017,Compact<block_iq2_xs>);
        VFE_TP(2018,Compact<block_iq3_xxs>);
        VFE_TP(2021,Compact<block_iq3_s>);
        VFE_TP(2022,Compact<block_iq2_s>);
#endif
#ifdef VFEXPERT_DIRECT4
        VFE_TP(compact_q4_k,Q4Direct<false>);
#endif
        default: invalid("TP2 weight type");
    }
#undef VFE_TP
}
} // namespace detail
#ifdef VFEXPERT_TPDIRECT
#include "tppack.cuh"
#endif
// Only use on a fresh device-resident TP2 slice. This transforms exactly
// 524288 GGUF blocks, half the extent of compact_inplace.
inline int tp_compact_inplace(cudaStream_t s,void * resident,int t) {
    if(!resident || (uintptr_t(resident)&15u) || t<0 || t>=1000)
        detail::invalid("TP2 compact resident or type");
    auto * p=static_cast<detail::U *>(resident);
    constexpr int blocks=detail::tp_blocks/32;
    (void)s;(void)p;(void)blocks;
    switch(t) {
#ifdef VFEXPERT_COMPACT
#define VFE_COMPACT_TP(N,T) case N: detail::compact_tiles<detail::T><<<blocks,256,0,s>>>(p); return 2000+N
        VFE_COMPACT_TP(16,block_iq2_xxs);
        VFE_COMPACT_TP(17,block_iq2_xs);
        VFE_COMPACT_TP(18,block_iq3_xxs);
        VFE_COMPACT_TP(21,block_iq3_s);
        VFE_COMPACT_TP(22,block_iq2_s);
#undef VFE_COMPACT_TP
#endif
#ifdef VFEXPERT_DIRECT4
        case 12: detail::q4_tiles<false><<<blocks,256,0,s>>>(p,p);return compact_q4_k;
#endif
        default:return t;
    }
}
inline bool tp_supported(int t) {
#ifdef VFEXPERT_TPDIRECT
    if(t==direct_iq3_s)return true;
#ifdef VFEXPERT_DIRECT2
    if(t==direct_iq2)return true;
#endif
#ifdef VFEXPERT_DIRECT3
    if(t==direct_iq3_xxs)return true;
#endif
#endif
#ifdef VFEXPERT_COMPACT
    if(t==2016 || t==2017 || t==2018 || t==2021 || t==2022)return true;
#endif
#ifdef VFEXPERT_DIRECT4
    if(t==compact_q4_k)return true;
#endif
    return t==10 || t==11 || t==12 || t==13 || t==14 || t==16 || t==17 || t==18 || t==21 || t==22 || t==23 || t==29;
}
inline size_t tp_scratch_bytes(int maxN) {
    if(maxN<=0)return 0;
    size_t bytes=size_t(maxN)*64*sizeof(detail::Q8);
#ifdef VFEXPERT_GROUP
    bytes+=detail::queue_bytes(maxN);
#endif
#ifdef VFEXPERT_HMMA
    if(maxN>=detail::hmma_min && bytes<detail::hmma_bytes_needed(maxN,2))
        bytes=detail::hmma_bytes_needed(maxN,2);
#endif
    return bytes;
}
inline void tplaunch(cudaStream_t stream,int N,const float * x,const int * ids,
                     const void * gate,int tgate,const void * up,int tup,const void * down,int tdown,
                     float * out,void * scratch) {
    if(N==0)return;
    if(N<0 || N>max_tokens || !x || !ids || !gate || !up || !down || !out || !scratch ||
       (uintptr_t(scratch)&3u) || !tp_supported(tgate) || !tp_supported(tup) || !tp_supported(tdown))
        detail::invalid("TP2 shape, pointer or type");
#ifdef VFEXPERT_HMMA
    if(N>=detail::hmma_min && tgate==tup && detail::hmma_type(tup) && detail::hmma_type(tdown) &&
       !((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u)) {
        detail::hmma_launch<2>(stream,N,x,ids,gate,up,tup,down,tdown,out,scratch);
        return;
    }
#endif
    auto * q=static_cast<detail::Q8 *>(scratch);
    detail::quantize<false><<<N*8,256,0,stream>>>(x,nullptr,q);
    int * queue=nullptr;
#ifdef VFEXPERT_GROUP
    if(N>=detail::group_min && tgate==tup) {
        queue=reinterpret_cast<int *>(q+N*64);
        detail::schedule<<<1,256,0,stream>>>(ids,N*8,queue);
    }
#endif
    if(tgate==tup) {
        detail::tp_dispatch<2048,true>(stream,N,tup,up,gate,q,ids,out,queue);
        detail::quantize<false><<<N*8,256,0,stream>>>(out,nullptr,q);
    } else {
        float * z=out+N*8*256;
        detail::tp_dispatch<2048,false>(stream,N,tgate,gate,nullptr,q,ids,out);
        detail::tp_dispatch<2048,false>(stream,N,tup,up,nullptr,q,ids,z);
        detail::quantize<true><<<N*8,256,0,stream>>>(out,z,q);
    }
    detail::tp_dispatch<256,false>(stream,N,tdown,down,nullptr,q,ids,out,queue);
}
} // namespace vfexpert
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

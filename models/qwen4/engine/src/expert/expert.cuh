#pragma once
// Native Volta routed MoE. Raw little-endian GGUF, no GGML dependency.
// Caller owns stream, resident model tensors, routing, shared expert and
// final probability weighting. All work is enqueued on the supplied stream.
#include "expert.h"
#if defined(VFEXPERT_SOLO_REINDEX) && !defined(VFEXPERT_COMPACT)
#error "SOLO_REINDEX requires COMPACT"
#endif
#include "arithmetic.cuh"
#ifdef VFEXPERT_SOLO_STAGE
#if !defined(VFEXPERT_SOLO_STRIPE) || !defined(VFEXPERT_SOLO_REINDEX) || !defined(VFEXPERT_SOLO_THREE)
#error "SOLO_STAGE needs SOLO_STRIPE, SOLO_REINDEX and SOLO_THREE"
#endif
#if defined(VFEXPERT_SOLO_FOLD_BITS) && VFEXPERT_SOLO_FOLD_BITS>0
#error "SOLO_STAGE uses the plain magnitude grid"
#endif
#endif
#ifdef VFEXPERT_WARP_QUEUE
#include "matched.cuh"
#endif
#ifdef VFEXPERT_HMMA
#include "hmma_words.cuh"
#ifdef VFEXPERT_HGRID
#include "hmma_grid.cuh"
#endif
#endif
#ifdef VFEXPERT_DIRECT3
#include "direct3.cuh"
#endif
#ifdef VFEXPERT_DIRECT4
#include "direct4.cuh"
#endif
#ifdef VFEXPERT_COMPACT
#include "compact.cuh"
#endif
#ifdef VFEXPERT_DIRECT2
#include "direct2.cuh"
#endif
#include <cstdlib>
#include <cstdio>
#include <cmath>

#ifdef VFEXPERT_OUT_OF_LINE
#define VFE_API
#else
#define VFE_API inline
#endif
namespace vfexpert {
namespace detail {
constexpr int threads=128;
constexpr int tensor_blocks=256*4096;
constexpr size_t aux_offset=size_t(tensor_blocks)*128;
struct Direct {};

static inline void invalid(const char * why) {
    std::fprintf(stderr,"vfexpert invalid call (%s)\n",why);
    std::abort();
}
static __global__ void pack(const block_iq3_s * w, Nibbles * q, Aux * a) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int b=i>>3, g=i&7;
    q[i]=unpack_group(w[b],g);
    if (g==0) {
        a[b].d=w[b].d;
#pragma unroll
        for (int j=0; j<4; ++j) a[b].scales[j]=w[b].scales[j];
    }
}
#ifdef VFEXPERT_DIRECT2
constexpr size_t aux2_offset=size_t(tensor_blocks)*96;
template<class T> static __global__ void pack2(const T * w,IQ2N * q,IQ2Aux * a) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int b=i>>3,g=i&7;
    q[i]=iq2_unpack(w[b],g);
    a[b].scales[g]=iq2_scale(w[b],g);
    if (g==0) a[b].d=w[b].d;
}
#endif
#ifdef VFEXPERT_DIRECT3
static __global__ void pack3(const block_iq3_xxs * w,Nibbles * q,Aux * a) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int b=i>>3,g=i&7;
    q[i]=xxs_unpack(w[b],g);
    if(g==0) a[b]=xxs_aux(w[b]);
}
#endif
static __device__ __forceinline__ float silu_mul(float a,float u) {
    return u*(a/(1.0f+expf(-a)));
}

// One warp per group of 32. The scale used to form the codes is unrounded.
// The dot sees the same half-rounded scale as a GGML Q8_1 block.
template<bool combine>
static __global__ void quantize(const float * x,const float * up,Q8 * q) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=x[i];
    if constexpr (combine) a=silu_mul(a,up[i]);
    float mx=fabsf(a);
#pragma unroll
    for (int step=16; step>0; step>>=1)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,step));
    const float d=mx/127.0f;
    const int lane=i&31;
    q[i/32].qs[lane]=mx==0.0f ? 0 : int8_t(roundf(a/d));
    if (lane==0) q[i/32].d=__half2float(__float2half_rn(d));
}

template<class T,int TP=1>
static __device__ __forceinline__ float partial(const void * w,int b,int g,const Q8 & x) {
    if constexpr (std::is_same_v<T,Direct>) {
        const auto * q=static_cast<const Nibbles *>(w);
        const auto * a=reinterpret_cast<const Aux *>(static_cast<const uint8_t *>(w)+aux_offset/TP);
        return direct_dot(q[b*8+g],a[b],g,x);
#ifdef VFEXPERT_DIRECT3
    } else if constexpr (std::is_same_v<T,IQ3XXSDirect>) {
        const auto * q=static_cast<const Nibbles *>(w);
        const auto * a=reinterpret_cast<const Aux *>(static_cast<const uint8_t *>(w)+aux_offset/TP);
        return xxs_dot(q[b*8+g],a[b],g,x);
#endif
#ifdef VFEXPERT_DIRECT4
    } else if constexpr (std::is_same_v<T,Q4Direct<true>>) {
        return q4_direct_dot<true>(w,b,g,x);
    } else if constexpr (std::is_same_v<T,Q4Direct<false>>) {
        return q4_direct_dot<false>(w,b,g,x);
#endif
#ifdef VFEXPERT_COMPACT
    } else if constexpr (IsCompact<T>::value) {
        return compact_dot<typename T::Raw>(w,b,g,x);
#endif
#ifdef VFEXPERT_DIRECT2
    } else if constexpr (std::is_same_v<T,IQ2Direct>) {
        const auto * q=static_cast<const IQ2N *>(w);
        const auto * a=reinterpret_cast<const IQ2Aux *>(static_cast<const uint8_t *>(w)+aux2_offset/TP);
        return (fp16(a[b].d)*x.d)*iq2_direct_score(q[b*8+g],a[b].scales[g],x.qs);
#endif
    } else {
        return dot(static_cast<const T *>(w)[b],g,x);
    }
}

template<int width>
static __device__ __forceinline__ float reduce(float x) {
#pragma unroll
    for (int step=width/2; step>0; step>>=1)
        x+=__shfl_xor_sync(0xffffffffu,x,step,width);
    return x;
}

template<class T,int K,bool fused>
static __global__ __launch_bounds__(threads) void project(
        const void * weights,const void * gate,const Q8 * x,const int * ids,float * out) {
    constexpr int width=K==512 ? 16 : 32;
    constexpr int M=K==512 ? 2048 : 512;
    const int slot=blockIdx.y;
    const int expert=ids[slot];
    const int lane=threadIdx.x%width;
    const int row=blockIdx.x*(threads/width)+threadIdx.x/width;
    float u=0.f,a=0.f;
    // The entire CTA has the same expert, so skipped routes do not diverge.
    if (unsigned(expert)<256u) {
        const int base=expert*4096+row*(K/256);
        const Q8 * y=x+(K==512 ? slot : slot/8)*(K/32);
#pragma unroll
        for (int i=lane; i<K/32; i+=width) {
            u+=partial<T>(weights,base+i/8,i&7,y[i]);
            if constexpr (fused) a+=partial<T>(gate,base+i/8,i&7,y[i]);
        }
        u=reduce<width>(u);
        if constexpr (fused) a=reduce<width>(a);
    }
    if (lane==0) {
        if constexpr (fused) u=silu_mul(a,u);
        out[slot*M+row]=u;
    }
}

#ifdef VFEXPERT_FAST
#include "fast.cuh"
#endif
#ifdef VFEXPERT_GROUP
#include "group.cuh"
#endif
#ifdef VFEXPERT_HMMA
#include "hmma.cuh"
#endif
template<int K,bool fused>
static inline void dispatch(cudaStream_t s,int n,int t,const void * w,const void * gate,const Q8 * x,
                            const int * ids,float * out,const int * queue=nullptr) {
    const dim3 grid(K==512 ? 2048*16/threads : 512*32/threads,8*n);
#ifdef VFEXPERT_GROUP
#define VFE_CASE(N,T) case N: submit<T,K,fused>(grid,s,w,gate,x,ids,out,queue); break
#else
    (void)queue;
#define VFE_CASE(N,T) case N: project<T,K,fused><<<grid,threads,0,s>>>(w,gate,x,ids,out); break
#endif
    switch (t) {
        VFE_CASE(10,block_q2_k);
        VFE_CASE(11,block_q3_k);
        VFE_CASE(12,block_q4_k);
#ifdef VFEXPERT_EXTRA_K
        VFE_CASE(13,block_q5_k);
        VFE_CASE(14,block_q6_k);
#endif
        VFE_CASE(16,block_iq2_xxs);
        VFE_CASE(17,block_iq2_xs);
        VFE_CASE(18,block_iq3_xxs);
        VFE_CASE(21,block_iq3_s);
        VFE_CASE(22,block_iq2_s);
        VFE_CASE(23,block_iq4_xs);
        VFE_CASE(29,block_iq1_m);
        VFE_CASE(direct_iq3_s,Direct);
#ifdef VFEXPERT_DIRECT3
        VFE_CASE(direct_iq3_xxs,IQ3XXSDirect);
#endif
#ifdef VFEXPERT_DIRECT4
        VFE_CASE(direct_q4_k,Q4Direct<true>);
        VFE_CASE(compact_q4_k,Q4Direct<false>);
#endif
#ifdef VFEXPERT_COMPACT
        VFE_CASE(2016,Compact<block_iq2_xxs>);
        VFE_CASE(2017,Compact<block_iq2_xs>);
        VFE_CASE(2018,Compact<block_iq3_xxs>);
        VFE_CASE(2021,Compact<block_iq3_s>);
        VFE_CASE(2022,Compact<block_iq2_s>);
#endif
#ifdef VFEXPERT_DIRECT2
        VFE_CASE(direct_iq2,IQ2Direct);
#endif
        default: invalid("weight type");
    }
#undef VFE_CASE
}
} // namespace detail
#ifdef VFEXPERT_SOLO_STRIPE
} // namespace vfexpert
#include "hmma_words.cuh"
#include "solo/qstripe.cuh"
#ifdef VFEXPERT_SOLO_STAGE
#include "solo/stage.cuh"
#endif
namespace vfexpert {
static_assert(detail::group_factor>=4,"SOLO_STRIPE requires a four-slot queue");
#endif

#ifdef VFEXPERT_COMPACT
VFE_API int compact_inplace(cudaStream_t stream,void * resident,int rawtype) {
    if (!resident || (uintptr_t(resident)&3u) || rawtype>=1000 || rawtype<0)
        detail::invalid("compact resident or type");
    auto * p=static_cast<detail::U *>(resident);
    constexpr int blocks=detail::tensor_blocks/32;
    switch(rawtype) {
        case 16: detail::compact_tiles<detail::block_iq2_xxs><<<blocks,256,0,stream>>>(p); break;
        case 17: detail::compact_tiles<detail::block_iq2_xs><<<blocks,256,0,stream>>>(p); break;
        case 18: detail::compact_tiles<detail::block_iq3_xxs><<<blocks,256,0,stream>>>(p); break;
        case 21: detail::compact_tiles<detail::block_iq3_s><<<blocks,256,0,stream>>>(p); break;
        case 22: detail::compact_tiles<detail::block_iq2_s><<<blocks,256,0,stream>>>(p); break;
        default: return rawtype;
    }
    return rawtype+2000;
}
#endif
VFE_API bool supported(int type) {
#ifdef VFEXPERT_DIRECT3
    if (type==direct_iq3_xxs) return true;
#endif
#ifdef VFEXPERT_DIRECT4
    if (type==direct_q4_k || type==compact_q4_k) return true;
#endif
#ifdef VFEXPERT_COMPACT
    if (type==2016 || type==2017 || type==2018 || type==2021 || type==2022) return true;
#endif
#ifdef VFEXPERT_DIRECT2
    if (type==direct_iq2) return true;
#endif
#ifdef VFEXPERT_EXTRA_K
    if (type==13 || type==14) return true;
#endif
    return type==10 || type==11 || type==12 || type==16 || type==17 || type==18 || type==21 || type==22 ||
           type==23 || type==29 || type==direct_iq3_s;
}
VFE_API size_t scratch_bytes(int maxN) {
    if (maxN<=0) return 0;
    size_t bytes=size_t(maxN)*8*16*sizeof(detail::Q8);
#ifdef VFEXPERT_GROUP
    bytes+=detail::queue_bytes(maxN);
#endif
#ifdef VFEXPERT_HMMA
    if (maxN>=detail::hmma_min && bytes<detail::hmma_bytes_needed(maxN))
        bytes=detail::hmma_bytes_needed(maxN);
#endif
    return bytes;
}
VFE_API size_t prepack_bytes() {
    return size_t(detail::tensor_blocks)*(128+sizeof(detail::Aux));
}
VFE_API void prepack_iq3_s(cudaStream_t stream,const void * raw,void * packed) {
    if (!raw || !packed || raw==packed || (uintptr_t(packed)&15u)) detail::invalid("prepack");
    auto * a=reinterpret_cast<detail::Aux *>(static_cast<uint8_t *>(packed)+detail::aux_offset);
    detail::pack<<<detail::tensor_blocks*8/256,256,0,stream>>>(
        static_cast<const detail::block_iq3_s *>(raw),static_cast<detail::Nibbles *>(packed),a);
}
#ifdef VFEXPERT_DIRECT2
VFE_API size_t prepack_iq2_bytes() {
    return size_t(detail::tensor_blocks)*(96+sizeof(detail::IQ2Aux));
}
VFE_API void prepack_iq2(cudaStream_t stream,const void * raw,int type,void * packed) {
    if (!raw || !packed || raw==packed || (uintptr_t(packed)&3u)) detail::invalid("prepack IQ2");
    auto * q=static_cast<detail::IQ2N *>(packed);
    auto * a=reinterpret_cast<detail::IQ2Aux *>(static_cast<uint8_t *>(packed)+detail::aux2_offset);
    const int blocks=detail::tensor_blocks*8/256;
    switch (type) {
        case 16: detail::pack2<<<blocks,256,0,stream>>>(static_cast<const detail::block_iq2_xxs *>(raw),q,a); break;
        case 17: detail::pack2<<<blocks,256,0,stream>>>(static_cast<const detail::block_iq2_xs *>(raw),q,a); break;
        case 22: detail::pack2<<<blocks,256,0,stream>>>(static_cast<const detail::block_iq2_s *>(raw),q,a); break;
        default: detail::invalid("IQ2 type");
    }
}
#endif
#ifdef VFEXPERT_DIRECT3
VFE_API void prepack_iq3_xxs(cudaStream_t stream,const void * raw,void * packed) {
    if (!raw || !packed || raw==packed || (uintptr_t(packed)&15u)) detail::invalid("prepack IQ3_XXS");
    auto * a=reinterpret_cast<detail::Aux *>(static_cast<uint8_t *>(packed)+detail::aux_offset);
    detail::pack3<<<detail::tensor_blocks*8/256,256,0,stream>>>(
        static_cast<const detail::block_iq3_xxs *>(raw),static_cast<detail::Nibbles *>(packed),a);
}
#endif
#ifdef VFEXPERT_DIRECT4
VFE_API void compact_q4_inplace(cudaStream_t stream,void * resident) {
    if (!resident || (uintptr_t(resident)&15u)) detail::invalid("compact Q4_K");
    auto * p=static_cast<detail::U *>(resident);
    detail::q4_tiles<false><<<detail::tensor_blocks/32,256,0,stream>>>(p,p);
}
VFE_API size_t prepack_q4_bytes() {
    return size_t(detail::tensor_blocks)*148;
}
VFE_API void prepack_q4_k(cudaStream_t stream,const void * raw,void * packed) {
    if (!raw || !packed || raw==packed || (uintptr_t(raw)&3u) || (uintptr_t(packed)&15u))
        detail::invalid("prepack Q4_K");
    detail::q4_tiles<true><<<detail::tensor_blocks/32,256,0,stream>>>(
        static_cast<const detail::U *>(raw),static_cast<detail::U *>(packed));
}
#endif
VFE_API void launch(cudaStream_t stream,int N,const float * x,const int * ids,
                    const void * gate,int tgate,const void * up,int tup,const void * down,int tdown,
                    float * out,void * scratch) {
    if (N==0) return;
    if (N<0 || N>max_tokens || !x || !ids || !gate || !up || !down || !out || !scratch ||
        (uintptr_t(scratch)&3u) || !supported(tgate) || !supported(tup) || !supported(tdown))
        detail::invalid("shape, pointer or type");
#ifdef VFEXPERT_HMMA
    if (N>=detail::hmma_min && tgate==tup && detail::hmma_type(tup) && detail::hmma_type(tdown) &&
        !((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u)) {
        detail::hmma_launch(stream,N,x,ids,gate,up,tup,down,tdown,out,scratch);
        return;
    }
#endif
#ifdef VFEXPERT_SOLO_STRIPE
    // The two projection kernels use the ordinary Q8 byte budget. Small
    // buckets launch more CTAs to hide decode latency. HMMA prefill keeps
    // the original dispatch and all noncompact combinations fall through.
#ifdef VFEXPERT_SOLO_STAGE
    if(solo::stage::try_run(stream,N,x,ids,gate,tgate,up,tup,down,tdown,out,scratch,N<=12 ? 31 : 32))return;
#else
    if(N>=detail::group_min && N<=16 && tgate==tup && solo::compact(tup) && solo::compact(tdown)) {
#ifdef VFEXPERT_SOLO_REINDEX
        using Codec=bits::Resident;
#else
        using Codec=solo::Original;
#endif
#ifdef VFEXPERT_SOLO_THREE
        constexpr bool exact3=true;
#else
        constexpr bool exact3=false;
#endif
        solo::run<4,Codec,exact3>(stream,N,x,ids,gate,up,tup,down,tdown,out,scratch,N==16 ? 0 : 1);
        return;
    }
#endif
#endif
#ifdef VFEXPERT_FAST
    if (N<=16 && tgate==tup) {
        detail::fast_launch(stream,N,x,ids,gate,up,tup,down,tdown,out,scratch);
        return;
    }
#endif
    auto * q=static_cast<detail::Q8 *>(scratch);
    detail::quantize<false><<<N*2048/256,256,0,stream>>>(x,nullptr,q);
    int * queue=nullptr;
#ifdef VFEXPERT_GROUP
    if (N>=detail::group_min && tgate==tup) {
        queue=reinterpret_cast<int *>(q+N*8*16);
        detail::schedule<<<1,256,0,stream>>>(ids,N*8,queue);
    }
#endif
    // First half of the final output allocation is free until down starts.
    if (tgate==tup) {
        detail::dispatch<2048,true>(stream,N,tup,up,gate,q,ids,out,queue);
        detail::quantize<false><<<N*8*512/256,256,0,stream>>>(out,nullptr,q);
    } else {
        float * z=out+N*8*512;
        detail::dispatch<2048,false>(stream,N,tgate,gate,nullptr,q,ids,out);
        detail::dispatch<2048,false>(stream,N,tup,up,nullptr,q,ids,z);
        detail::quantize<true><<<N*8*512/256,256,0,stream>>>(out,z,q);
    }
    detail::dispatch<512,false>(stream,N,tdown,down,nullptr,q,ids,out,queue);
}
} // namespace vfexpert
#undef VFE_API
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

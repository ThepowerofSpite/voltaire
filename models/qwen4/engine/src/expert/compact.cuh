#pragma once
// Exact in-place tile transpose for aligned reads. Identical resident bytes.
// One workgroup stages 32 raw superblocks before committing the same extent.
#include "arithmetic.cuh"
#ifdef VFEXPERT_SOLO_REINDEX
#include "solo/layout.cuh"
#endif
#if defined(__CUDACC__)
#define VFE_COMPACT_FN static __device__ __forceinline__
#else
#define VFE_COMPACT_FN static inline
#endif
namespace vfexpert { namespace detail {
template<class T> struct Compact { using Raw=T; };
template<class T> struct IsCompact : std::false_type {};
template<class T> struct IsCompact<Compact<T>> : std::true_type {};

template<class T> VFE_COMPACT_FN void transpose_one(const T & w,U * dst,int i) {
    constexpr bool s3=std::is_same_v<T,block_iq3_s>;
    constexpr bool x3=std::is_same_v<T,block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,block_iq2_s>;
    constexpr bool xs=std::is_same_v<T,block_iq2_xs>;
    const int g=i&7;
#ifdef VFEXPERT_SOLO_REINDEX
    const auto z=::vfexpert::bits::Resident::encode<T>(hmma_words<T>(&w,0,g,false));
    dst[i]=z.lo;dst[i+256]=z.hi;
    if constexpr(s3 || x3)dst[i+512]=z.aux;
#else
    if constexpr (s2) {
        dst[i]=load2(w.qs,g);
        dst[i+256]=load2(w.qs,8+g);
    } else {
        dst[i]=load2(w.qs,2*g);
        dst[i+256]=load2(w.qs,2*g+1);
        if constexpr (s3) dst[i+512]=load2(w.signs,g);
        if constexpr (x3) dst[i+512]=load2(w.qs,16+g);
    }
#endif
    auto * p=reinterpret_cast<uint8_t *>(dst+(s3 || x3 ? 768 : 512));
    if constexpr (s2 || s3) {
#ifdef VFEXPERT_SOLO_REINDEX
        p[i]=uint8_t(z.h);
#else
        p[i]=w.qh[g];
#endif
        p+=256;
    }
    if constexpr (s3) {
        if (!(g&1)) p[i/2]=w.scales[g/2];
        p+=128;
    }
    if constexpr (s2 || xs) {
        p[i]=w.scales[g];
        p+=256;
    }
    if (g==0) reinterpret_cast<uint16_t *>(p)[i/8]=w.d;
}
template<class T>
VFE_COMPACT_FN float compact_dot(const void * src,int b,int g,const Q8 & x) {
    constexpr bool s3=std::is_same_v<T,block_iq3_s>;
    constexpr bool x3=std::is_same_v<T,block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,block_iq2_s>;
    constexpr bool xs=std::is_same_v<T,block_iq2_xs>;
    const int i=(b&31)*8+g;
    const U * tile=static_cast<const U *>(src)+(b>>5)*(32*sizeof(T)/4);
    const U lo=tile[i], hi=tile[i+256];
    const U aux=s3 || x3 ? tile[i+512] : hi;
    const auto * p=reinterpret_cast<const uint8_t *>(tile+(s3 || x3 ? 768 : 512));
    int h=0,scale=0;
    if constexpr (s2 || s3) {
        h=p[i];
        p+=256;
    }
    if constexpr (s3) {
        scale=(p[i/2]>>((g&1)*4))&15;
        p+=128;
    }
    if constexpr (s2 || xs) {
        scale=p[i];
        p+=256;
    }
    const float d=fp16(reinterpret_cast<const uint16_t *>(p)[b&31]);
#ifdef VFEXPERT_SOLO_REINDEX
    return (d*x.d)*::vfexpert::bits::Resident::score<T>(lo,hi,aux,U(h),scale,x.qs);
#else
    return (d*x.d)*score_words<T>(lo,hi,aux,h,scale,x.qs);
#endif
}
#if defined(__CUDACC__)
template<class T> static __global__ void compact_tiles(U * ptr) {
    constexpr int words=32*sizeof(T)/4;
    __shared__ U original[words];
    U * tile=ptr+blockIdx.x*words;
    const int t=threadIdx.x;
    for (int i=t;i<words;i+=256) original[i]=tile[i];
    __syncthreads();
    const T & w=reinterpret_cast<const T *>(original)[t/8];
    transpose_one(w,tile,t);
}
#endif
} } // namespace vfexpert::detail
#undef VFE_COMPACT_FN
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

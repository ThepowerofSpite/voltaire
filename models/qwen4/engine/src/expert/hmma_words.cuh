#pragma once
// Widen the original IQ code groups to signed bytes and two binary scales.
// These are the unrounded mathematical GGUF weights, prior to DP4A's
// activation quantization and integer accumulation convention.
#include "arithmetic.cuh"
#if defined(__CUDACC__)
#define VFE_HD static __device__ __forceinline__
#else
#define VFE_HD static inline
#endif
namespace vfexpert { namespace detail {
struct HWords {
    U lo,hi,aux,h;
    float d0,d1;
};
struct HBytes { U lo,hi; };
template<class T>
VFE_HD HWords hmma_words(const void * src,int b,int g,bool compact) {
    constexpr bool s3=std::is_same_v<T,block_iq3_s>;
    constexpr bool x3=std::is_same_v<T,block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,block_iq2_s>;
    constexpr bool xs=std::is_same_v<T,block_iq2_xs>;
    constexpr bool x2=std::is_same_v<T,block_iq2_xxs>;
    static_assert(s3 || x3 || s2 || xs || x2);
    U lo,hi,aux,h=0,scale=0;
    float d;
    if (compact) {
        const int i=(b&31)*8+g;
        const U * tile=static_cast<const U *>(src)+(b>>5)*(32*sizeof(T)/4);
        lo=tile[i]; hi=tile[i+256];
        aux=s3 || x3 ? tile[i+512] : hi;
        const auto * p=reinterpret_cast<const uint8_t *>(tile+(s3 || x3 ? 768 : 512));
        if constexpr (s2 || s3) {h=p[i];p+=256;}
        if constexpr (s3) {scale=(p[i/2]>>((g&1)*4))&15u;p+=128;}
        if constexpr (s2 || xs) {scale=p[i];p+=256;}
        d=fp16(reinterpret_cast<const uint16_t *>(p)[b&31]);
    } else {
        const T & w=static_cast<const T *>(src)[b];
        if constexpr (s2) {
            lo=load2(w.qs,g);
            hi=aux=load2(w.qs,g+8);
        } else {
            lo=load2(w.qs,2*g);hi=load2(w.qs,2*g+1);
            if constexpr (s3) aux=load2(w.signs,g);
            else if constexpr (x3) aux=load2(w.qs,16+g);
            else aux=hi;
        }
        if constexpr (s3 || s2) h=w.qh[g];
        if constexpr (s3) scale=(w.scales[g/2]>>((g&1)*4))&15u;
        if constexpr (s2 || xs) scale=w.scales[g];
        d=fp16(w.d);
    }
    float d0,d1;
    if constexpr(s3) {
        d0=d1=d*int(1+2*scale);
    } else if constexpr(x3 || x2) {
        d0=d1=d*int(1+2*(aux>>28))*(x3 ? 0.25f : 0.125f);
    } else {
        d0=d*int(1+2*(scale&15))*0.125f;
        d1=d*int(1+2*(scale>>4))*0.125f;
    }
    return {lo,hi,aux,h,d0,d1};
}
template<class T>
VFE_HD HBytes hmma_bytes(HWords w,int j) {
    constexpr bool s3=std::is_same_v<T,block_iq3_s>;
    constexpr bool x3=std::is_same_v<T,block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,block_iq2_s>;
    constexpr bool x2=std::is_same_v<T,block_iq2_xxs>;
    U a,b,signs;
    const U pair=(j<2 ? w.lo : w.hi)>>(16*(j&1));
    if constexpr (s3 || x3) {
        if constexpr (s3) {
            a=iq3s_grid[(pair&255u)|(((w.h>>(2*j))&1u)<<8)];
            b=iq3s_grid[((pair>>8)&255u)|(((w.h>>(2*j+1))&1u)<<8)];
            signs=w.aux>>(8*j);
        } else {
            a=iq3xxs_grid[pair&255u];
            b=iq3xxs_grid[(pair>>8)&255u];
            signs=parity_byte(w.aux>>(7*j));
        }
    } else {
        uint64_t grid;
        if constexpr (s2) {
            grid=iq2s_grid[((w.lo>>(8*j))&255u)|(((w.h>>(2*j))&3u)<<8)];
            signs=w.aux>>(8*j);
        } else if constexpr (x2) {
            grid=iq2xxs_grid[(w.lo>>(8*j))&255u];
            signs=parity_byte(w.aux>>(7*j));
        } else {
            grid=iq2xs_grid[pair&511u];
            signs=parity_byte(pair>>9);
        }
        a=U(grid);b=U(grid>>32);
    }
    return {signed4<s3>(a,signs),signed4<s3>(b,signs>>4)};
}
} } // namespace vfexpert::detail
#undef VFE_HD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
#include "hmma_words.cuh"
#include "halfgrid.cuh"
#if defined(__CUDACC__)
#define VFE_HG_FN static __device__ __forceinline__
#else
#define VFE_HG_FN static inline
#endif
namespace vfexpert { namespace detail {
// Two signed half values per word. Low two sign bits become the two half
// sign bits in one IMAD followed by LOP3. Higher bits must be below bit 16.
VFE_HG_FN U hmma_signpair(U v,U s) {
    return v^((s*0x40008000u)&0x80008000u);
}
VFE_HG_FN uint64_t hmma_signquad(uint64_t v,U s) {
    return uint64_t(hmma_signpair(U(v),s)) | (uint64_t(hmma_signpair(U(v>>32),s>>2))<<32);
}
template<class T>
VFE_HG_FN HGrid8 half_word(HWords w,int j) {
    constexpr bool s3=std::is_same_v<T,block_iq3_s>;
    constexpr bool x3=std::is_same_v<T,block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,block_iq2_s>;
    constexpr bool x2=std::is_same_v<T,block_iq2_xxs>;
    const U pair=(j<2 ? w.lo : w.hi)>>(16*(j&1));
    HGrid8 q;U signs;
    if constexpr(s3) {
        q.lo=h_iq3s[(pair&255u)|(((w.h>>(2*j))&1u)<<8)];
        q.hi=h_iq3s[((pair>>8)&255u)|(((w.h>>(2*j+1))&1u)<<8)];
        signs=(w.aux>>(8*j))&255u;
    } else if constexpr(x3) {
        q.lo=h_iq3xxs[pair&255u];q.hi=h_iq3xxs[(pair>>8)&255u];
        signs=parity_byte(w.aux>>(7*j));
    } else if constexpr(s2) {
        q=h_iq2s[((w.lo>>(8*j))&255u)|(((w.h>>(2*j))&3u)<<8)];
        signs=(w.aux>>(8*j))&255u;
    } else if constexpr(x2) {
        q=h_iq2xxs[(w.lo>>(8*j))&255u];
        signs=parity_byte(w.aux>>(7*j));
    } else {
        q=h_iq2xs[pair&511u];
        signs=parity_byte(pair>>9);
    }
    return {hmma_signquad(q.lo,signs),hmma_signquad(q.hi,signs>>4)};
}
#if defined(__CUDACC__)
VFE_HG_FN uint2 scale_grid(uint64_t v,__half2 scale) {
    const U a=U(v),b=U(v>>32);
    const __half2 x=__hmul2(*reinterpret_cast<const __half2 *>(&a),scale);
    const __half2 y=__hmul2(*reinterpret_cast<const __half2 *>(&b),scale);
    return make_uint2(*reinterpret_cast<const U *>(&x),*reinterpret_cast<const U *>(&y));
}
#endif
} } // namespace vfexpert::detail
#undef VFE_HG_FN
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

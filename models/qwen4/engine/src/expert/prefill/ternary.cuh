#pragma once
// IQ1_M consumes shifted ternary rows in units of 1/8. The sign flag
// determines whether a byte is 8q-7 or 8q-9. Fold that before DP4A.
#include "../arithmetic.cuh"
namespace vfexpert { namespace ternary {
namespace d=::vfexpert::detail;
using U=uint32_t;
struct Pair{U lo,hi;};
#ifdef __CUDACC__
#define VFE_TERNARY static __device__ __forceinline__
#else
#define VFE_TERNARY static inline
#endif
VFE_TERNARY Pair signed_words(U grid,U shift) {
    const U bias=(shift&8u)?0x77777777u:0x79797979u;
    // 119 or 121 + 8q is always in [119,137]. No cross-byte carry.
    return {(((grid<<3)&0x18181818u)+bias)^0x80808080u,
            (((grid>>1)&0x18181818u)+bias)^0x80808080u};
}
struct Group {U code,high,scale;float d0;};
VFE_TERNARY Group group(const d::block_iq1_m &w,int g) {
    const U code=d::load2(w.qs,g);
    const U hi=w.qh[g*2]+(U(w.qh[g*2+1])<<8);
    return {code,hi,U(w.scales[g/2])>>(6*(g&1)),d::fp16(d::iq1_scale(w))};
}
VFE_TERNARY Pair get(const U* table,Group a,int j) {
    const U q=(a.code>>(8*j))&255u,h=a.high>>(4*j);
    return signed_words(table[q|((h&7u)<<8)],h);
}
VFE_TERNARY int score(Group g,int lo,int hi) {
    return (1+2*int(g.scale&7))*lo+(1+2*int((g.scale>>3)&7))*hi;
}
#undef VFE_TERNARY
} } // namespace vfexpert::ternary
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

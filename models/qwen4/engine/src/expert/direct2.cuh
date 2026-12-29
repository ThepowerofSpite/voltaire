#pragma once
// Exact IQ2_S, IQ2_XS and IQ2_XXS direct selectors. No retuning or refitting.
#include "arithmetic.cuh"
#if defined(__CUDACC__)
#define VFE_D2 static __device__ __forceinline__
#else
#define VFE_D2 static inline
#endif
namespace vfexpert { namespace detail {
struct IQ2Direct {};
struct IQ2N { U a,b,c; };
struct IQ2Aux { uint16_t d; uint8_t scales[8]; };
static_assert(sizeof(IQ2N)==12 && sizeof(IQ2Aux)==10);

VFE_D2 U iq2_select(uint8_t v,U sign) {
    // The only available positive grid values are 8, 25 and 43.
    return (v==8 ? 0u : v==25 ? 1u : 2u) | ((sign&1u)<<2);
}
template<class T>
VFE_D2 U iq2_word(const T & w,int g,int j) {
    constexpr bool raw_s=std::is_same_v<T,block_iq2_s>;
    constexpr bool xs=std::is_same_v<T,block_iq2_xs>;
    static_assert(raw_s || xs || std::is_same_v<T,block_iq2_xxs>);
    uint64_t grid;
    U signs;
    if constexpr (raw_s) {
        grid=iq2s_grid[w.qs[4*g+j] | (((w.qh[g]>>(2*j))&3u)<<8)];
        signs=w.qs[32+4*g+j];
    } else if constexpr (xs) {
        const U q=w.qs[4*g+j];
        grid=iq2xs_grid[q&511u];
        signs=parity_byte(q>>9);
    } else {
        grid=iq2xxs_grid[(load2(w.qs,2*g)>>(8*j))&255u];
        signs=parity_byte(load2(w.qs,2*g+1)>>(7*j));
    }
    U packed=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int k=0;k<8;++k) packed |= iq2_select(uint8_t(grid>>(8*k)),signs>>k)<<(4*k);
    return packed;
}
template<class T> VFE_D2 uint8_t iq2_scale(const T & w,int g) {
    if constexpr (std::is_same_v<T,block_iq2_xxs>) {
        // One 4-bit scale per 32 coordinates. Duplicate it to share the same
        // integer evaluation as the two independent 16-coordinate scales.
        return uint8_t((load2(w.qs,2*g+1)>>28)*17u);
    } else return w.scales[g];
}
template<class T> VFE_D2 IQ2N iq2_unpack(const T & w,int g) {
    const U last=iq2_word(w,g,3);
    return {iq2_word(w,g,0)|((last<<3)&0x88888888u),
            iq2_word(w,g,1)|((last<<2)&0x88888888u),
            iq2_word(w,g,2)|((last<<1)&0x88888888u)};
}
VFE_D2 U iq2_lookup(U choice) {
    // Little-endian signed-byte LUT [8,25,43,0,-8,-25,-43,0].
#if defined(__CUDACC__)
    return __byte_perm(0x002b1908u,0x00d5e7f8u,choice&0x7777u);
#else
    constexpr uint64_t lut=0x00d5e7f8002b1908ull;
    U z=0;
    for(int i=0;i<4;++i) z|=U(uint8_t(lut>>(((choice>>(4*i))&7u)*8)))<<(8*i);
    return z;
#endif
}
VFE_D2 int iq2_dot8(U sel,const int8_t * x,int j,int sum) {
    return dot4(iq2_lookup(sel>>16),x,2*j+1,dot4(iq2_lookup(sel),x,2*j,sum));
}
VFE_D2 int iq2_direct_score(IQ2N q,int scale,const int8_t * x) {
    const U last=((q.a>>3)&0x11111111u) | ((q.b>>2)&0x22222222u) | ((q.c>>1)&0x44444444u);
    const int a=iq2_dot8(q.b,x,1,iq2_dot8(q.a,x,0,0));
    const int b=iq2_dot8(last,x,3,iq2_dot8(q.c,x,2,0));
    return (a*(scale&15)+b*(scale>>4)+(a+b)/2)/4;
}
} } // namespace vfexpert::detail
#undef VFE_D2
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

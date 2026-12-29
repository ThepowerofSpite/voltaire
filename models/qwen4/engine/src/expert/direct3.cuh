#pragma once
// Exact 16-entry IQ3_XXS signed lookup via two complementary PRMTs.
// See README.md for the algebra and scale layout.
#include "arithmetic.cuh"
#if defined(__CUDACC__)
#define VFE_D3 static __device__ __forceinline__
#else
#define VFE_D3 static inline
#endif
namespace vfexpert { namespace detail {
struct IQ3XXSDirect {};
VFE_D3 U xxs_code(uint8_t m,U sign) {
    // m = 4,12,20,28,36,44,52 or 62. The right shift still maps 62 to 7.
    return ((m>>3)&3u) | ((sign&1u)<<2) | ((m&32u)>>2);
}
VFE_D3 U xxs_lut(U choices) {
    // c<8 returns A[c] XOR sign(B[c]), where B has no negative bytes.
    // c>=8 returns sign(A[c-8]) XOR B[c-8]. A's high four bytes are
    // negative, so these slots receive the complement of the stored B.
#if defined(__CUDACC__)
    U p,q;
    asm("prmt.b32 %0, 0x1c140c04, 0xe4ecf4fc, %1;" : "=r"(p) : "r"(choices));
    asm("prmt.b32 %0, 0x3e342c24, 0x3d332b23, %1;" : "=r"(q) : "r"(choices^0x8888u));
    return p^q;
#else
    constexpr uint64_t A=0xe4ecf4fc1c140c04ull, B=0x3d332b233e342c24ull;
    U z=0;
    for(int j=0;j<4;++j) {
        U c=(choices>>(4*j))&15u;
        U a=(A>>((c&7)*8))&255u,b=(B>>((c&7)*8))&255u;
        U p=(c<8 ? a : a>=128 ? 255u : 0u),q=(c>=8 ? b : b>=128 ? 255u : 0u);
        z|=(p^q)<<(8*j);
    }
    return z;
#endif
}
VFE_D3 Nibbles xxs_unpack(const block_iq3_xxs & w,int g) {
    Nibbles v;
    const U aux=load2(w.qs,16+g);
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=0;j<4;++j) {
        U c=0,s=parity_byte(aux>>(7*j));
#if defined(__CUDACC__)
#pragma unroll
#endif
        for(int k=0;k<2;++k) {
            U m=iq3xxs_grid[w.qs[8*g+2*j+k]];
#if defined(__CUDACC__)
#pragma unroll
#endif
            for(int i=0;i<4;++i)
                c|=xxs_code(uint8_t(m>>(8*i)),s>>(4*k+i))<<(16*k+4*i);
        }
        v.v[j]=c;
    }
    return v;
}
VFE_D3 Aux xxs_aux(const block_iq3_xxs & w) {
    Aux a;
    a.d=w.d;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int i=0;i<4;++i)
        a.scales[i]=uint8_t((w.qs[67+8*i]>>4) | (w.qs[71+8*i]&240u));
    return a;
}
VFE_D3 float xxs_dot(const Nibbles & v,const Aux & a,int g,const Q8 & x) {
    int lo=0,hi=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=0;j<4;++j) {
        lo=dot4(xxs_lut(v.v[j]),x.qs,2*j,lo);
        hi=dot4(xxs_lut(v.v[j]>>16),x.qs,2*j+1,hi);
    }
    const int s=lo+hi;
    const int scale=(a.scales[g/2]>>((g&1)*4))&15;
    return (fp16(a.d)*x.d)*((s*scale+s/2)/2);
}
} } // namespace vfexpert::detail
#undef VFE_D3
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

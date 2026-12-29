#pragma once
// Radix ModelOpt NVFP4. Adjacent columns occupy adjacent low, high nibbles.
#include <cstdint>
#include <cstddef>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define VFN_FN static __device__ __forceinline__
#else
#include <cstring>
#include <cmath>
#define VFN_FN static inline
#endif
namespace vfexpert { namespace nv4 {
struct Matrix {
    const uint8_t * weight;         // [256,M,K/2] in original U8 order
    const uint8_t * weight_scale;   // [256,M,K/16] F8_E4M3FN bytes
    const float * weight_scale_2;   // [256] F32, multiplicative
};
enum class Mode : int { tensor=0, exact32=1, q8=2, q15=4, q15_group=5, q15_bias=6, q15_bias_group=7, twofold=8, twofold_wide=9 };
constexpr size_t elements=size_t(256)*256*2048;
constexpr size_t weight_bytes=elements/2;
constexpr size_t scale_bytes=elements/16;
constexpr size_t global_bytes=256*sizeof(float);
constexpr size_t matrix_bytes=weight_bytes+scale_bytes+global_bytes;
constexpr size_t bf16_bytes=elements*sizeof(uint16_t);
namespace detail {
using U=uint32_t;
VFN_FN float half_value(uint16_t bits) {
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(bits));
#else
    _Float16 v;
    std::memcpy(&v,&bits,2);
    return float(v);
#endif
}
// Exponent bias 7 with finite e=15, m<=6. Preserve signed zeros.
// Values 0x7f and 0xff denote NaN and propagate to the diagnostic.
VFN_FN uint16_t e4_half(unsigned byte) {
    unsigned m=byte&127u;
    unsigned sign=(byte&128u)<<8;
    if(m==127u)return uint16_t(sign|0x7e00u);
    if(m<8u) {
#if defined(__CUDACC__)
        return uint16_t(sign|__half_as_ushort(__float2half_rn(float(m)*0.001953125f)));
#else
        const _Float16 h=_Float16(float(m)*0.001953125f);
        uint16_t bits;std::memcpy(&bits,&h,2);
        return uint16_t(bits|sign);
#endif
    }
    return uint16_t(sign|(0x2000u+(m<<7)));
}
VFN_FN float e4(unsigned byte) {return half_value(e4_half(byte));}
VFN_FN U sign_bytes(U c) {
    // An ordinary selector returns byte 0x80. Its sign-extending twin
    // returns 0xff. Shift the low bit of each byte into its sign bit.
#if defined(__CUDACC__)
    U s;
    asm("prmt.b32 %0, 0x80808080, 0x80808080, %1;" : "=r"(s) : "r"(c));
    return (s<<7)&0x80808080u;
#else
    U mask=0;
    for(int i=0;i<4;++i)mask|=((c>>(4*i+3))&1u)<<(8*i+7);
    return mask;
#endif
}
VFN_FN U magnitudes(U c,U a,U b) {
#if defined(__CUDACC__)
    return __byte_perm(a,b,c&0x7777u);
#else
    uint64_t lut=uint64_t(a)|(uint64_t(b)<<32);
    U z=0;
    for(int i=0;i<4;++i)z|=U((lut>>(((c>>(4*i))&7u)*8))&255u)<<(8*i);
    return z;
#endif
}
// Each E2M1 code has a binary16 representation whose low byte vanishes.
// One byte permutation selects all four magnitude bytes simultaneously.
VFN_FN U high_bytes(U c) {
    return magnitudes(c,0x3e3c3800u,0x46444240u)|sign_bytes(c);
}
VFN_FN U int_bytes(U c) {
    // Integer codes equal to 2*E2M1, for the optional DP4A path.
    const U m=magnitudes(c,0x03020100u,0x0c080604u);
    const U bit=sign_bytes(c)>>7;
    // Mask high bits before adding one to prevent carries
    // between lanes when a negative-zero code appears.
    const U mask=bit*255u;
    const U v=((m^mask)&0x7f7f7f7fu)+bit;
    return v^((mask&0x80808080u));
}
// Two complementary PRMT selectors expand four E2M1 codes into four
// biased integers 12 + 2*w. Positive values select the low table, negative
// values select the high table. The unused table sign-extends zero since
// its entries are all in [0,24]. Both encodings of zero expand to 12.
VFN_FN U biased_bytes(U c) {
#if defined(__CUDACC__)
    U a,b;
    asm("prmt.b32 %0, 0x0f0e0d0c, 0x18141210, %1;" : "=r"(a) : "r"(c));
    asm("prmt.b32 %0, 0x090a0b0c, 0x00040608, %1;" : "=r"(b) : "r"(c^0x8888u));
    return a|b;
#else
    const U a=magnitudes(c,0x0f0e0d0cu,0x18141210u);
    const U b=magnitudes(c,0x090a0b0cu,0x00040608u);
    const U mask=(sign_bytes(c)>>7)*255u;
    return (a&~mask)|(b&mask);
#endif
}
VFN_FN float e4_direct(unsigned byte) {
#if defined(__CUDACC__)
    if(byte>=127u)return e4(byte);
    const float shifted=__uint_as_float(0x3c000000u+(byte<<20));
    return byte<8u ? shifted*2.f-0.015625f : shifted;
#else
    if(byte>=127u)return e4(byte);
    U bits=0x3c000000u+(byte<<20);
    float shifted;std::memcpy(&shifted,&bits,4);
    return byte<8u ? shifted*2.f-0.015625f : shifted;
#endif
}
VFN_FN float e2(unsigned code) {
    return half_value(uint16_t(high_bytes(code)<<8));
}
VFN_FN float value(Matrix w,int expert,int index) {
    const size_t g=size_t(expert)*524288+index;
    const U c=(w.weight[g/2]>>(4*(g&1)))&15u;
    return (e2(c)*e4(w.weight_scale[g/16]))*w.weight_scale_2[expert];
}
} } } // namespace vfexpert::nv4::detail
#undef VFN_FN
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

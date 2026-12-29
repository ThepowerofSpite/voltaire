#pragma once
// GGUF block layout names and packed code arithmetic are private to vfexpert.
// Grid provenance and the MIT notice are in grids.cuh.
#include "grids.cuh"
#ifdef VFEXPERT_SIGN_TABLE
#include "signed.cuh"
#endif
#include <cstdint>
#include <type_traits>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define VFE_FN static __device__ __forceinline__
#else
#include <cstring>
#define VFE_FN static inline
#endif
namespace vfexpert { namespace detail {
using U = uint32_t;
struct block_iq3_s { uint16_t d; uint8_t qs[64],qh[8],signs[32],scales[4]; };
struct block_iq3_xxs { uint16_t d; uint8_t qs[96]; };
struct block_iq2_s { uint16_t d; uint8_t qs[64],qh[8],scales[8]; };
struct block_iq2_xs { uint16_t d,qs[32]; uint8_t scales[8]; };
struct block_iq2_xxs { uint16_t d,qs[32]; };
struct block_iq1_m { uint8_t qs[32],qh[16]; uint16_t scales[4]; };
struct block_q2_k { uint8_t scales[16],qs[64]; uint16_t d,dmin; };
struct block_q3_k { uint8_t hmask[32],qs[64],scales[12]; uint16_t d; };
struct block_q4_k { uint16_t d,dmin; uint8_t scales[12],qs[128]; };
struct block_q5_k { uint16_t d,dmin; uint8_t scales[12],qh[32],qs[128]; };
struct block_q6_k { uint8_t ql[128],qh[64]; int8_t scales[16]; uint16_t d; };
struct block_iq4_xs { uint16_t d,scales_h; uint8_t scales_l[4],qs[128]; };
static_assert(sizeof(block_q2_k)==84 && sizeof(block_q3_k)==110 && sizeof(block_iq4_xs)==136);
static_assert(sizeof(block_q5_k)==176 && sizeof(block_q6_k)==210);
struct alignas(4) Q8 { float d; int8_t qs[32]; };
static_assert(sizeof(block_iq3_s)==110 && sizeof(block_iq3_xxs)==98 &&
    sizeof(block_iq2_s)==82 && sizeof(block_iq2_xs)==74 && sizeof(block_iq2_xxs)==66);
static_assert(sizeof(block_iq1_m)==56 && sizeof(block_q4_k)==144 && sizeof(Q8)==36);

VFE_FN float fp16(uint16_t bits) {
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(bits));
#else
    _Float16 f;
    std::memcpy(&f,&bits,2);
    return float(f);
#endif
}
// Four consecutive sign bits -> one 0xff or 0x00 byte per sign.
// Raw PTX PRMT uses sign extension for selectors 8..11. __byte_perm would mask them.
VFE_FN U spread(U bits) {
    const U x = (bits & 15u) * 0x10204080u;
#if defined(__CUDACC__)
    U m;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"(x));
    return m;
#else
    return ((x >> 7) & 0x01010101u) * 255u;
#endif
}
template<bool odd> VFE_FN U signed4(const U grid, const U bits) {
    const U mask = spread(bits);
    if constexpr (odd) {
        // For odd m, -m = ~m + 1 = m XOR 0xfe independently per byte.
        return grid ^ (mask & 0xfefefefeu);
    } else {
        // All grid bytes are nonzero, so adding one never carries to the next byte.
        return (grid ^ mask) + (mask & 0x01010101u);
    }
}
VFE_FN U load2(const void * x, int word) {
#if defined(__CUDACC__)
    const auto * p = static_cast<const uint16_t *>(x) + 2*word;
    return U(p[0]) | (U(p[1]) << 16);
#else
    U r;
    std::memcpy(&r, static_cast<const unsigned char *>(x) + 4 * word, 4);
    return r;
#endif
}
VFE_FN U parity_byte(U s) {
    s &= 127;
#if defined(__CUDACC__)
    return s | ((__popc(s) & 1u) << 7);
#else
    return s | ((__builtin_popcount(s) & 1u) << 7);
#endif
}
VFE_FN int dot4(U w, const int8_t * x, int index, int sum) {
#if defined(__CUDACC__)
    return __dp4a(int(w),reinterpret_cast<const int *>(x)[index],sum);
#else
    for (int k = 0; k < 4; ++k) sum += int(int8_t(w >> (8*k))) * int(x[4*index + k]);
    return sum;
#endif
}

// One thread owns one 32-element Q8_1 group, g in [0,8). Keep the pinned
// CUDA integer divisions, including truncation toward zero on negative sums.
template<class T> VFE_FN int score_words(U lo,U hi,U aux,U h,int scale,const int8_t * x) {
    constexpr bool s3 = std::is_same_v<T, block_iq3_s>;
    constexpr bool s2 = std::is_same_v<T, block_iq2_s>;
    constexpr bool x3 = std::is_same_v<T, block_iq3_xxs>;
    constexpr bool x2 = std::is_same_v<T, block_iq2_xxs>;
    constexpr bool xs = std::is_same_v<T, block_iq2_xs>;
    static_assert(s3 || s2 || x3 || x2 || xs);
    int a = 0, b = 0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) {
        U gl, gh, signs;
        if constexpr (s3 || x3) {
            const U pair = (j < 2 ? lo : hi) >> (16*(j&1));
            const U u = (pair & 255u) | (((h >> (2*j)) & 1u) << 8);
            const U v = ((pair >> 8) & 255u) | (((h >> (2*j+1)) & 1u) << 8);
#ifdef VFEXPERT_SIGN_TABLE
            if constexpr (s3) {
                signs = aux >> (8*j);
                gl = signed_iq3s_grid[u | ((signs & 15u)<<9)];
                gh = signed_iq3s_grid[v | (((signs>>4) & 15u)<<9)];
            } else {
                signs = parity_byte(aux >> (7*j));
                gl = signed_iq3xxs_grid[u | ((signs & 15u)<<8)];
                gh = signed_iq3xxs_grid[v | ((signs>>4)<<8)];
            }
#else
            if constexpr (s3) {
                gl = iq3s_grid[u]; gh = iq3s_grid[v];
                signs = aux >> (8*j);
            } else {
                gl = iq3xxs_grid[u]; gh = iq3xxs_grid[v];
                signs = parity_byte(aux >> (7*j));
            }
#endif
        } else {
            uint64_t grid;
            if constexpr (s2) {
                grid = iq2s_grid[((lo >> (8*j)) & 255u) | (((h >> (2*j)) & 3u) << 8)];
                signs = aux >> (8*j);
            } else if constexpr (x2) {
                grid = iq2xxs_grid[(lo >> (8*j)) & 255u];
                signs = parity_byte(aux >> (7*j));
            } else {
                const U pair = (j < 2 ? lo : hi) >> (16*(j&1));
                grid = iq2xs_grid[pair & 511u];
                signs = parity_byte(pair >> 9);
            }
            gl = U(grid); gh = U(grid >> 32);
        }
        int z = j < 2 ? a : b;
#ifdef VFEXPERT_SIGN_TABLE
        if constexpr (s3 || x3) {
            z = dot4(gl,x,2*j,z);
            z = dot4(gh,x,2*j+1,z);
        } else
#endif
        {
            z = dot4(signed4<s3>(gl, signs), x, 2*j, z);
            z = dot4(signed4<s3>(gh, signs >> 4), x, 2*j+1, z);
        }
        if (j < 2) a = z; else b = z;
    }
    const int s = a + b;
    if constexpr (s3) {
        return s * (1 + 2*scale);
    } else if constexpr (x3) {
        return (s * int(aux >> 28) + s/2)/2;
    } else if constexpr (x2) {
        return s * int((aux >> 27) | 1) / 8;
    } else {
        return (a * (scale & 15) + b * (scale >> 4) + s/2)/4;
    }
}

template<class T> VFE_FN int score(const T & w, int g, const int8_t * x) {
    constexpr bool s3 = std::is_same_v<T, block_iq3_s>;
    constexpr bool s2 = std::is_same_v<T, block_iq2_s>;
    constexpr bool x3 = std::is_same_v<T, block_iq3_xxs>;
    constexpr bool x2 = std::is_same_v<T, block_iq2_xxs>;
    constexpr bool xs = std::is_same_v<T, block_iq2_xs>;
    static_assert(s3 || s2 || x3 || x2 || xs);
    U lo, hi = 0, aux = 0, h = 0;
    if constexpr (s2) {
        lo = load2(w.qs, g);
        aux = load2(w.qs, 8 + g);
        h = w.qh[g];
    } else {
        lo = load2(w.qs, 2*g);
        hi = load2(w.qs, 2*g+1);
        if constexpr (s3) {
            h = w.qh[g];
            aux = load2(w.signs, g);
        }
        if constexpr (x3) aux = load2(w.qs, 16 + g);
        if constexpr (x2) aux = hi;
    }
    int scale=0;
    if constexpr (s3) scale=(w.scales[g/2] >> ((g&1)*4)) & 15;
    if constexpr (s2 || xs) scale=w.scales[g];
    return score_words<T>(lo,hi,aux,h,scale,x);
}

// IQ1_M packs the shared half in the high four bits of four scale words.
// The shifted ternary code has units of 1/8, so all corrections stay integral.
VFE_FN uint16_t iq1_scale(const block_iq1_m & w) {
    const auto * a=w.scales;
    return uint16_t((a[0]>>12) | ((a[1]>>8)&0x00f0) | ((a[2]>>4)&0x0f00) | (a[3]&0xf000));
}
VFE_FN int iq1_score8(const block_iq1_m & w, int g, const int8_t * x) {
    int total=0;
    const U scales = w.scales[g/2] >> (6*(g&1));
    const U q=load2(w.qs,g);
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int i=0; i<4; ++i) {
        const U high = w.qh[2*g+i/2] >> (4*(i&1));
        const U grid = iq1s_grid_gpu[((q>>(8*i))&255u) | ((high&7u)<<8)];
        const int sum = dot4(0x01010101u,x,2*i+1,dot4(0x01010101u,x,2*i,0));
        const int pos = dot4((grid>>4)&0x0f0f0f0fu,x,2*i+1,dot4(grid&0x0f0f0f0fu,x,2*i,0));
        const int sc = 1+2*int((scales>>(3*(i/2)))&7u);
        total += sc*(8*pos-((high&8u)?9:7)*sum);
    }
    return total;
}
template<class T> VFE_FN float q45_dot(const T & w, int g, const Q8 & x) {
    const uint8_t * s=w.scales;
    const int a=g<4 ? (s[g]&63) : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    const int b=g<4 ? (s[g+4]&63) : (s[g+4]>>4) | ((s[g]>>6)<<4);
    int pos=0,sum=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j=0; j<8; ++j) {
        U q=(load2(w.qs,8*(g/2)+j)>>(4*(g&1)))&0x0f0f0f0fu;
        if constexpr (std::is_same_v<T,block_q5_k>) q |= ((load2(w.qh,j)>>g)&0x01010101u)<<4;
        pos=dot4(q,x.qs,j,pos);
        sum=dot4(0x01010101u,x.qs,j,sum);
    }
    return fp16(w.d)*(x.d*(a*pos)) - fp16(w.dmin)*(x.d*(b*sum));
}
VFE_FN float q6_dot(const block_q6_k & w,int g,const Q8 & x) {
    int a=0,b=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j=0;j<8;++j) {
        const U lo=(load2(w.ql,16*(g/4)+8*(g&1)+j)>>(2*(g&2)))&0x0f0f0f0fu;
        const U hi=(load2(w.qh,8*(g/4)+j)>>(2*(g&3)))&0x03030303u;
        const U q=lo|(hi<<4);
        // q minus 32, sign extended independently for four packed bytes.
        const U sign=(((~q)>>5)&0x01010101u)*0xe0u;
        const U v=(q&0x1f1f1f1fu)|sign;
        if (j<4) a=dot4(v,x.qs,j,a);
        else b=dot4(v,x.qs,j,b);
    }
    return (fp16(w.d)*x.d)*(a*w.scales[2*g]+b*w.scales[2*g+1]);
}
VFE_FN U iq4_lut(U code) {
#if defined(__CUDACC__)
    U sel=(code&7u)|((code>>4)&0x70u)|((code>>8)&0x700u)|((code>>12)&0x7000u);
    U lo=__byte_perm(0xbfad9881u,0xf6eaddcfu,sel);
    U hi=__byte_perm(0x26190d01u,0x71594535u,sel);
    U mask=((code&0x08080808u)>>3)*255u;
    return (lo&~mask)|(hi&mask);
#else
    static constexpr int8_t tbl[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    U r=0;
    for (int k=0;k<4;++k) r|=U(uint8_t(tbl[(code>>(8*k))&15u]))<<(8*k);
    return r;
#endif
}
VFE_FN float q2_dot(const block_q2_k & w,int g,const Q8 & x) {
    const int base=(g>>2)*8,shift=2*(g&3);
    const int sc0=w.scales[2*g],sc1=w.scales[2*g+1];
    int p0=0,p1=0,s0=0,s1=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int k=0;k<4;++k) {
        const U q0=(load2(w.qs,base+k)>>shift)&0x03030303u;
        const U q1=(load2(w.qs,base+4+k)>>shift)&0x03030303u;
        p0=dot4(q0,x.qs,k,p0);
        s0=dot4(0x01010101u,x.qs,k,s0);
        p1=dot4(q1,x.qs,4+k,p1);
        s1=dot4(0x01010101u,x.qs,4+k,s1);
    }
    return fp16(w.d)*(x.d*((sc0&15)*p0+(sc1&15)*p1)) - fp16(w.dmin)*(x.d*((sc0>>4)*s0+(sc1>>4)*s1));
}
VFE_FN int q3_scale(const block_q3_k & w,int is) {
    const int lo4=is<8 ? (w.scales[is]&15) : (w.scales[is-8]>>4);
    const int hi2=(w.scales[8+(is&3)]>>(2*(is>>2)))&3;
    return (lo4|(hi2<<4))-32;
}
VFE_FN float q3_dot(const block_q3_k & w,int g,const Q8 & x) {
    const int base=(g>>2)*8,shift=2*(g&3);
    int a=0,b=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int k=0;k<8;++k) {
        const U lo2=(load2(w.qs,base+k)>>shift)&0x03030303u;
        const U hm=load2(w.hmask,k);
        const U v=lo2|((((~hm)>>g)&0x01010101u)*0xfcu);
        if (k<4) a=dot4(v,x.qs,k,a);
        else b=dot4(v,x.qs,k,b);
    }
    return (fp16(w.d)*x.d)*(q3_scale(w,2*g)*a+q3_scale(w,2*g+1)*b);
}
VFE_FN float iq4_xs_dot(const block_iq4_xs & w,int g,const Q8 & x) {
    int acc=0;
#if defined(__CUDACC__)
    const uint2 hdr=*reinterpret_cast<const uint2 *>(&w);
    const uint16_t d_bits=uint16_t(hdr.x),sh=uint16_t(hdr.x>>16);
    const int ls=int((hdr.y>>(4*g))&15u)|int(((sh>>(2*g))&3u)<<4);
    const uint2 * qp=reinterpret_cast<const uint2 *>(w.qs+16*g);
    const uint2 q0=qp[0],q1=qp[1];
    const U qv[4]={q0.x,q0.y,q1.x,q1.y};
#pragma unroll
    for (int j=0;j<4;++j) {
        acc=dot4(iq4_lut(qv[j]),x.qs,j,acc);
        acc=dot4(iq4_lut(qv[j]>>4),x.qs,j+4,acc);
    }
    return (fp16(d_bits)*x.d)*((ls-32)*acc);
#else
    const int ls=((w.scales_l[g>>1]>>(4*(g&1)))&15)|(((w.scales_h>>(2*g))&3)<<4);
    for (int j=0;j<4;++j) {
        const U q=load2(w.qs,4*g+j);
        acc=dot4(iq4_lut(q),x.qs,j,acc);
        acc=dot4(iq4_lut(q>>4),x.qs,j+4,acc);
    }
    return (fp16(w.d)*x.d)*((ls-32)*acc);
#endif
}
template<class T> VFE_FN float dot(const T & w,int g,const Q8 & x) {
    if constexpr (std::is_same_v<T,block_iq1_m>) {
        return (fp16(iq1_scale(w))*x.d)*(iq1_score8(w,g,x.qs)*0.125f);
    } else if constexpr (std::is_same_v<T,block_q2_k>) {
        return q2_dot(w,g,x);
    } else if constexpr (std::is_same_v<T,block_q3_k>) {
        return q3_dot(w,g,x);
    } else if constexpr (std::is_same_v<T,block_q4_k> || std::is_same_v<T,block_q5_k>) {
        return q45_dot(w,g,x);
    } else if constexpr (std::is_same_v<T,block_q6_k>) {
        return q6_dot(w,g,x);
    } else if constexpr (std::is_same_v<T,block_iq4_xs>) {
        return iq4_xs_dot(w,g,x);
    } else {
        return (fp16(w.d)*x.d) * score(w,g,x.qs);
    }
}

// Optional lossless IQ3_S expansion, 128 aligned bytes and six auxiliary
// bytes per superblock. The original half and four integer scales survive.
struct alignas(16) Nibbles { U v[4]; };
struct Aux { uint16_t d; uint8_t scales[4]; };
static_assert(sizeof(Nibbles)==16 && sizeof(Aux)==6);
VFE_FN U expand_unsigned(U v) {
    return (((v >> 1) & 0x0f0f0f0fu) + 0x08080808u) & 0x0f0f0f0fu;
}
VFE_FN Nibbles unpack_group(const block_iq3_s & w,int g) {
    Nibbles r;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j=0; j<4; ++j) {
        U h=w.qh[g]>>(2*j);
        U lo=iq3s_grid[w.qs[8*g+2*j]+256*(h&1)];
        U hi=iq3s_grid[w.qs[8*g+2*j+1]+256*((h>>1)&1)];
        U z=w.signs[4*g+j];
        r.v[j]=expand_unsigned(signed4<true>(lo,z)) | (expand_unsigned(signed4<true>(hi,z>>4))<<4);
    }
    return r;
}
template<bool cached=false>
VFE_FN float direct_dot(const Nibbles & q,const Aux & a,int g,const Q8 & x,int sum=0) {
    int lo=0,hi=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j=0; j<4; ++j) {
        U v=q.v[j];
        lo=dot4(v&0x0f0f0f0fu,x.qs,2*j,lo);
        hi=dot4((v>>4)&0x0f0f0f0fu,x.qs,2*j+1,hi);
        if constexpr (!cached) sum=dot4(0x01010101u,x.qs,2*j+1,dot4(0x01010101u,x.qs,2*j,sum));
    }
    const int scale=1+2*((a.scales[g/2]>>((g&1)*4))&15);
    return (fp16(a.d)*x.d) * ((2*(lo+hi)-15*sum)*scale);
}
} } // namespace vfexpert::detail
#undef VFE_FN
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

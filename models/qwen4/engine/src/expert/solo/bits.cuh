#pragma once
// Alternative bit transpose inside each 32-element compact group. No byte
// expansion. The first stage writes a transposed sign matrix to simplify
// sign-extension by PRMT. The second packs whole indices consecutively.
#include "../hmma_words.cuh"
#if defined(__CUDACC__)
#define VFE_BITS static __device__ __forceinline__
#else
#define VFE_BITS static inline
#endif
namespace vfexpert { namespace bits {
namespace d=::vfexpert::detail;
using U=uint32_t;
using d::HWords;
using d::HBytes;
template<class T>
constexpr bool s3=std::is_same_v<T,d::block_iq3_s>;
template<class T>
constexpr bool x3=std::is_same_v<T,d::block_iq3_xxs>;
template<class T>
constexpr bool s2=std::is_same_v<T,d::block_iq2_s>;
template<class T>
constexpr bool xs=std::is_same_v<T,d::block_iq2_xs>;
template<class T>
constexpr bool x2=std::is_same_v<T,d::block_iq2_xxs>;
VFE_BITS U funnel(U a,U b,int n) {
#if defined(__CUDACC__)
    return __funnelshift_r(a,b,n);
#else
    return (a>>n)|(b<<(32-n));
#endif
}
VFE_BITS U columns(U src) {
    U dst=0;
    for(int j=0;j<4;++j)
        for(int k=0;k<8;++k)
            dst|=((src>>(8*j+k))&1u)<<(j+4*(k/4)+8*(k%4));
    return dst;
}
VFE_BITS U restore_parity(U a) {
    // x[31:28] = XOR of all eight originally encoded positions per group
    // (seven signs and one unrelated bit). XOR back for even parity.
    U x=a^(a<<16);
    x^=x<<8;
    x^=x<<4;
    return a^(x&0xf0000000u);
}
VFE_BITS U column_mask(U signs,int j) {
#if defined(__CUDACC__)
    U mask;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(signs<<(7-j)));
    return mask;
#else
    return ((signs>>j)&0x01010101u)*255u;
#endif
}
VFE_BITS U sign(U w,U mask) {
    return (w^mask)+(mask&0x01010101u);
}
template<class T,bool indices>
VFE_BITS HWords pack(HWords w) {
    static_assert(s3<T> || x3<T> || s2<T> || xs<T> || x2<T>);
    if constexpr(s3<T> || s2<T>)w.aux=columns(w.aux);
    else {
        U raw=0,low=0,carry=w.aux>>28;
        for(int j=0;j<4;++j) {
            U z=w.aux>>(7*j);
            if constexpr(xs<T>) {
                U v=(j<2 ? w.lo : w.hi)>>((j&1)*16);
                z=v>>9;
                low|=(v&511u)<<(9*j);
                if(j==3)carry=(v&511u)>>5;
            }
            raw|=(z&127u)<<(8*j);
        }
        w.aux=columns(raw)|(carry<<28);
        if constexpr(xs<T>)w.lo=low;
    }
    if constexpr(indices && s3<T>) {
        U a=0,b=0,c=0;
        for(int j=0;j<8;++j) {
            U v=(((j<4 ? w.lo : w.hi)>>(8*(j&3)))&255u)|(((w.h>>j)&1)<<8);
            if(j<=3)a|=v<<(9*j);
            if(j==3)b|=v>>5;
            if(j>=4)b|=v<<(9*j-32);
            if(j==7)c=v>>1;
        }
        w.lo=a;w.hi=b;w.h=c;
    }
    if constexpr(indices && s2<T>) {
        U a=0,h=0;
        for(int j=0;j<4;++j) {
            U v=((w.lo>>(8*j))&255u)|(((w.h>>(2*j))&3u)<<8);
            a|=v<<(10*j);
            if(j==3)h=v>>2;
        }
        w.lo=a;w.h=h;
    }
    if constexpr(s2<T> || xs<T> || x2<T>)w.hi=w.aux;
    return w;
}
VFE_BITS U index9(HWords w,int i) {
    if(i<3)return (w.lo>>(9*i))&511u;
    if(i==3)return funnel(w.lo,w.hi,27)&511u;
    if(i<7)return (w.hi>>(9*i-32))&511u;
    return funnel(w.hi,w.h,31);
}
template<bool indices>
struct Format {
    template<class T>
    VFE_BITS HBytes bytes(HWords w,int j) {
        U a,b,signs=w.aux;
        if constexpr(!s2<T> && !s3<T>)signs=restore_parity(signs);
        if constexpr(s3<T> && indices) {
            a=d::iq3s_grid[index9(w,2*j)];
            b=d::iq3s_grid[index9(w,2*j+1)];
        } else if constexpr(s3<T> || x3<T>) {
            const U pair=(j<2 ? w.lo : w.hi)>>(16*(j&1));
            if constexpr(s3<T>) {
                a=d::iq3s_grid[(pair&255u)|(((w.h>>(2*j))&1u)<<8)];
                b=d::iq3s_grid[((pair>>8)&255u)|(((w.h>>(2*j+1))&1u)<<8)];
            } else {
                a=d::iq3xxs_grid[pair&255u];
                b=d::iq3xxs_grid[(pair>>8)&255u];
            }
        } else {
            uint64_t grid;
            if constexpr(s2<T>) {
                U index;
                if constexpr(indices)index=j<3 ? ((w.lo>>(10*j))&1023u) : funnel(w.lo,w.h,30);
                else index=((w.lo>>(8*j))&255u)|(((w.h>>(2*j))&3u)<<8);
                grid=d::iq2s_grid[index];
            } else if constexpr(x2<T>)grid=d::iq2xxs_grid[(w.lo>>(8*j))&255u];
            else {
                const U i=j<3 ? ((w.lo>>(9*j))&511u) : ((w.lo>>27)|((w.aux>>28)<<5));
                grid=d::iq2xs_grid[i];
            }
            a=U(grid);b=U(grid>>32);
        }
        const U m=column_mask(signs,j),n=column_mask(signs,j+4);
        if constexpr(s3<T>)return {a^(m&0xfefefefeu),b^(n&0xfefefefeu)};
        else return {sign(a,m),sign(b,n)};
    }
};
} } // namespace vfexpert::bits
#undef VFE_BITS
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

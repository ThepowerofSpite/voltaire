#pragma once
// A continuous trade between lookup table size and exposed sign planes.
// IQ3_S code = 9 magnitude bits plus four signs. Store L relative signs
// with the amplitude index, and 4-L columns outside the table unchanged.
#include "bits.cuh"
#include "../signed.cuh"
#if defined(__CUDACC__)
#define VFE_FOLD static __device__ __forceinline__
#else
#define VFE_FOLD static inline
#endif
namespace vfexpert { namespace bits {
template<int L>
struct Fold {
    static_assert(1<=L && L<=4);
    static constexpr int K=9+L,E=4-L;
    VFE_FOLD HWords pack(HWords w) {
        U words[4]={};
        for(int i=0;i<8;++i) {
            U key=((i<4 ? w.lo : w.hi)>>(8*(i&3)))&255u;
            key|=((w.h>>i)&1u)<<8;
            U s=(w.aux>>(4*i))&15u;
            if constexpr(E>0) {
                for(int k=0;k<E;++k) {
                    int j=8*(K+k)+i;
                    words[j>>5]|=((s>>(k+L))&1u)<<(j&31);
                }
                for(int k=0;k<L;++k)
                    s^=((s>>(L+(k+4*E-L)%E))&1u)<<k;
            }
            key|=(s&((1u<<L)-1u))<<9;
            int j=i*K;
            words[j>>5]|=key<<(j&31);
            if((j&31)+K>32)words[1+(j>>5)]|=key>>(32-(j&31));
        }
        w.lo=words[0];w.hi=words[1];w.aux=words[2];w.h=words[3];
        return w;
    }
    VFE_FOLD U one(HWords w,int i) {
        int shift=(K*i)&31;
        int n=(K*i)>>5;
        U x=n==0 ? w.lo : n==1 ? w.hi : w.aux;
        U y=n==0 ? w.hi : n==1 ? w.aux : w.h;
        U key=shift+K>32 ? funnel(x,y,shift) : x>>shift;
        U g=d::signed_iq3s_grid[key&((1u<<K)-1u)];
        if constexpr(E>0) {
            U z;
            if constexpr(E==1)z=w.h;
            else z=funnel(w.aux,w.h,8*(K-8));
            U mask=0;
#if defined(__CUDACC__)
            constexpr U permute=E==1 ? 0x8888u : E==2 ? 0x9898u : 0xa98au;
            asm("prmt.b32 %0, %1, 0, %2;" : "=r"(mask) : "r"(z<<(7-i)), "n"(permute));
#else
            for(int j=0;j<4;++j)
                mask|=(((z>>(8*((j+4*E-L)%E)+i))&1u)*255u)<<(8*j);
#endif
            g^=mask&0xfefefefeu;
        }
        return g;
    }
    template<class T>
    VFE_FOLD HBytes bytes(HWords w,int j) {
        static_assert(s3<T>);
        return {one(w,2*j),one(w,2*j+1)};
    }
};
} } // namespace vfexpert::bits
#undef VFE_FOLD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

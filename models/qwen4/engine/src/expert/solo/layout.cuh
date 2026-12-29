#pragma once
// Optional physical layout for compact IQ formats. Raw GGUF storage and
// scales are unchanged. All consumers in this binary must use the same flag.
#include "bits.cuh"
#if defined(VFEXPERT_SOLO_FOLD_BITS) && VFEXPERT_SOLO_FOLD_BITS>0
#include "fold.cuh"
#endif
#if defined(__CUDACC__)
#define VFE_LAYOUT static __device__ __forceinline__
#else
#define VFE_LAYOUT static inline
#endif
namespace vfexpert { namespace bits {
struct Resident {
    template<class T>
    VFE_LAYOUT HWords encode(HWords w) {
#if defined(VFEXPERT_SOLO_FOLD_BITS) && VFEXPERT_SOLO_FOLD_BITS>0
        if constexpr(s3<T>)return Fold<VFEXPERT_SOLO_FOLD_BITS>::pack(w);
#endif
        return pack<T,true>(w);
    }
    template<class T>
    VFE_LAYOUT HBytes bytes(HWords w,int j) {
#if defined(VFEXPERT_SOLO_FOLD_BITS) && VFEXPERT_SOLO_FOLD_BITS>0
        if constexpr(s3<T>)return Fold<VFEXPERT_SOLO_FOLD_BITS>::bytes<T>(w,j);
#endif
        return Format<true>::bytes<T>(w,j);
    }
    template<class T>
    VFE_LAYOUT int score(U lo,U hi,U aux,U h,int scale,const int8_t * x) {
        int a=0,b=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for(int j=0;j<4;++j) {
            auto v=bytes<T>({lo,hi,aux,h,0,0},j);
            int z=d::dot4(v.hi,x,2*j+1,d::dot4(v.lo,x,2*j,j<2 ? a : b));
            if(j<2)a=z;else b=z;
        }
        const int s=a+b;
        if constexpr(s3<T>)return s*(1+2*scale);
        else if constexpr(x3<T>)return (s*int(aux>>28)+s/2)/2;
        else if constexpr(x2<T>)return s*int((aux>>27)|1)/8;
        else return (a*(scale&15)+b*(scale>>4)+s/2)/4;
    }
};
} } // namespace vfexpert::bits
#undef VFE_LAYOUT
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

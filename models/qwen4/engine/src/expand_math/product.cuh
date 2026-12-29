#pragma once
// Exact SM70 alternatives to vf::expand::product<2048,8,kind>. The caller
// owns the same int8 rows and aligned scales as expand::call, with no copies.
// No layout conversion, scratch, static settings or graph-time allocations.
#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#define VFEXP_HD __host__ __device__
#else
#define VFEXP_HD
#endif
namespace vfexpandmath {
constexpr int K=2048,tile=8,lanes=32,lines=K/16;
constexpr int first_variant=1,last_variant=6;
namespace detail {
// A row bit may already reside in the lane ID through a static permutation
// of input rows. Otherwise resolve that bit during the register reduction.
template<int Mask> VFEXP_HD constexpr int perm(int lane) {
    return (lane>>2)&Mask;
}
template<int Mask,int Bit> VFEXP_HD constexpr int own(int lane,int j) {
    return j+((lane>>2)&Bit&~Mask);
}
template<int Mask,int Bit> VFEXP_HD constexpr int send(int lane,int j) {
    return own<Mask,Bit>(lane,j)^Bit;
}
VFEXP_HD constexpr int writer_row(int lane){return lane>>2;}
VFEXP_HD constexpr bool writer(int lane){return (lane&3)==0;}

#if defined(__CUDACC__) || defined(__CUDA__)
template<int Mask,int Bit> static __device__ __forceinline__
void fold(float (&a)[8],int lane) {
    #pragma unroll
    for(int j=0;j<Bit;j++){
        // Index only compile-time constants to keep a[] in registers.
        float x=a[j],y=a[j+Bit];
        const bool swap=own<Mask,Bit>(lane,0)!=0;
        float here=swap ? y : x,there=swap ? x : y;
        float peer=__shfl_xor_sync(0xffffffffu,there,4*Bit);
        a[j]=__fadd_rn(here,peer);
    }
}
template<int Mask> static __device__ __forceinline__
void reduce(float (&a)[8],int lane,int row,int m,int start,float* dst) {
    if constexpr(Mask<0) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            float v=a[j];
            #pragma unroll
            for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d));
            if(!lane)dst[(start+j)*m+row]=v;
        }
    } else {
        // xor 16, 8, 4 retains 4, 2, 1 independent sums per lane.
        // Low lane bits then finish xor 2 and 1 in eight disjoint groups.
        fold<Mask,4>(a,lane);fold<Mask,2>(a,lane);fold<Mask,1>(a,lane);
        float v=a[0];
        v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,2));
        v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,1));
        if(writer(lane))dst[(start+writer_row(lane))*m+row]=v;
    }
}
template<int Mask> static __device__ __forceinline__
void reduce_push(float (&a)[8],int lane,int row,int m,int start,float* dst,float* peer) {
    if constexpr(Mask<0) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            float v=a[j];
            #pragma unroll
            for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d));
            if(!lane){int idx=(start+j)*m+row;dst[idx]=v;peer[idx]=v;}
        }
    } else {
        fold<Mask,4>(a,lane);fold<Mask,2>(a,lane);fold<Mask,1>(a,lane);
        float v=a[0];
        v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,2));
        v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,1));
        if(writer(lane)){int idx=(start+writer_row(lane))*m+row;dst[idx]=v;peer[idx]=v;}
    }
}
template<bool Split>
static __device__ __forceinline__ int dot(int4 a,int4 b) {
    if constexpr(Split) {
        // Both sums are exact integers. Even 16*(-128)*(-128) fits.
        int l=__dp4a(a.x,b.x,__dp4a(a.y,b.y,0));
        int h=__dp4a(a.z,b.z,__dp4a(a.w,b.w,0));
        return l+h;
    } else return __dp4a(a.x,b.x,__dp4a(a.y,b.y,__dp4a(a.z,b.z,__dp4a(a.w,b.w,0))));
}
template<int Kind,int Mask,int Unroll,bool Split,int MinBlocks>
static __global__ __launch_bounds__(128,MinBlocks)
void kernel(int M,const int4* __restrict__ x,const float2* __restrict__ xm,
            const int4* __restrict__ w,const float* __restrict__ wm,float* __restrict__ y) {
    static_assert(Unroll==1||Unroll==2||Unroll==4,"K unroll");
    constexpr int prepared=Mask<0 ? 0 : Mask;
    int row=int(blockIdx.x)*4+(threadIdx.x>>5);
    if(row>=M)return;
    int lane=threadIdx.x&31,start=int(blockIdx.y)*8;
    const int4* a0=x+start*lines;
    const float2* m0=xm+start*(lines/2);
    int phase=perm<prepared>(lane)*lines+lane;
    float acc[8]={};
    #pragma unroll Unroll
    for(int u=0;u<4;u++) {
        int ii=row*lines+lane+u*32;
        int4 weight=w[ii];
        float d,b=0.f;
        if constexpr(Kind==2){
            float2 f=reinterpret_cast<const float2*>(wm)[ii/2];
            d=f.x;b=(lane&1) ? 0.f : f.y;
        } else d=wm[Kind==1 ? ii : ii/2];
        #pragma unroll
        for(int j=0;j<8;j++){
            int ij=(phase+u*32)^(j*lines);
            auto v=a0[ij];
            auto scale=m0[ij/2];
            int p=dot<Split>(weight,v);
            float f=__fmul_rn(d,scale.x);
            acc[j]=__fmaf_rn(f,float(p),acc[j]);
            if constexpr(Kind==2)acc[j]=__fmaf_rn(b,scale.y,acc[j]);
        }
    }
    reduce<Mask>(acc,lane,row,M,start,y);
}
template<int Kind> inline cudaError_t dispatch(cudaStream_t s,int N,int M,
        const int4* x,const float2* xm,const int4* w,const float* wm,float* y,int variant) {
    dim3 shape((M+3)/4,N/8);
    switch(variant) {
#define VFEXP_ARM(id,mask,unroll,split,blocks) \
        case id: kernel<Kind,mask,unroll,split,blocks><<<shape,128,0,s>>>(M,x,xm,w,wm,y);break
        VFEXP_ARM(1,0,2,false,1);   // nine shuffles, original reads
        VFEXP_ARM(2,6,2,false,1);   // preserve 128-byte contiguous x windows
        VFEXP_ARM(3,7,2,false,1);   // no register selects before folding
        VFEXP_ARM(4,-1,2,false,1);  // eight original five-step reductions
        VFEXP_ARM(5,0,1,false,6);   // limit register lifetime
        VFEXP_ARM(6,0,1,true,6);    // two shorter exact integer chains
#undef VFEXP_ARM
        default:return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
#endif
} // namespace detail
#if defined(__CUDACC__) || defined(__CUDA__)
// kind is the template kind in vf::expand::product, not w.type.
//   0 = t 8 or 23, 1 = t 14, 2 = t 12 or 13.
// M need not be a multiple of four. N must consist of complete eight-row
// tiles. Keep the original kernel for any other N. No implicit fallback.
inline cudaError_t launch(cudaStream_t s,int N,int M,int kind,const int4* x,
         const float2* xm,const int4* w,const float* wm,float* y,int variant) {
    if(N<=0||N>64||N%8||M<=0||M>1048576||!x||!xm||!w||!wm||!y||
       (reinterpret_cast<std::uintptr_t>(x)&15u)||(reinterpret_cast<std::uintptr_t>(w)&15u)||
       (reinterpret_cast<std::uintptr_t>(xm)&7u)||(reinterpret_cast<std::uintptr_t>(wm)&(kind==2?7u:3u))||
       (reinterpret_cast<std::uintptr_t>(y)&3u))return cudaErrorInvalidValue;
    switch(kind){
        case 0:return detail::dispatch<0>(s,N,M,x,xm,w,wm,y,variant);
        case 1:return detail::dispatch<1>(s,N,M,x,xm,w,wm,y,variant);
        case 2:return detail::dispatch<2>(s,N,M,x,xm,w,wm,y,variant);
        default:return cudaErrorInvalidValue;
    }
}
#endif
} // namespace vfexpandmath
#undef VFEXP_HD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

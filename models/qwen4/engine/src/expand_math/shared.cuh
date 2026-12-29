#pragma once
// Requires product.cuh in this directory. Staging is compatible with the
// 8-warp, one- or two-row CTA in vf::expand_tiles modes 2 and 6.
#include "product.cuh"
namespace vfexpandmath {
constexpr int last_shared_variant=6;
namespace detail {
// Rearrange registers before math by permuting only the high address
// bits on shared stores. Every lane loads a contiguous global vector.
// Smem read addresses are affine in j and k, even for Mask==7.
template<int Mask> inline
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr int scatter_x(int i) {
    return i^(perm<Mask>(i&31)*lines);
}
template<int Mask> inline
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr int scatter_m(int i) {
    return i^(perm<Mask>((i*2)&31)*(lines/2));
}

#if defined(__CUDACC__) || defined(__CUDA__)
template<int Kind,int Rows,int Mask,int Unroll,bool Split,int Resident>
static __global__ __launch_bounds__(256,Resident)
void shared_kernel(int M,const int4* __restrict__ x,const float2* __restrict__ xm,
                   const int4* __restrict__ w,const float* __restrict__ wm,float* __restrict__ y) {
    constexpr int count=tile*lines;
    __shared__ int4 sx[count];
    __shared__ float2 sm[count/2];
    int tid=threadIdx.x,lane=tid&31,start=int(blockIdx.y)*tile;
    int r=(int(blockIdx.x)*8+(tid>>5))*Rows;
    #pragma unroll
    for(int i=tid;i<count;i+=256)sx[scatter_x<Mask>(i)]=x[start*lines+i];
    #pragma unroll
    for(int i=tid;i<count/2;i+=256)sm[scatter_m<Mask>(i)]=xm[start*(lines/2)+i];
    __syncthreads();
    if(r>=M)return;
    float acc[Rows][tile]={};
    #pragma unroll Unroll
    for(int k=lane;k<lines;k+=32) {
        int4 weight[Rows];
        float d[Rows],b[Rows];
        #pragma unroll
        for(int h=0;h<Rows;h++) {
            int ii=((h==0||r+h<M)?(r+h):r)*lines+k;
            weight[h]=w[ii];
            if constexpr(Kind==2) {
                float2 f=reinterpret_cast<const float2*>(wm)[ii/2];
                d[h]=f.x;b[h]=(lane&1)?0.f:f.y;
            } else d[h]=wm[Kind==1 ? ii : ii/2];
        }
        #pragma unroll
        for(int j=0;j<tile;j++){
            int ij=k+j*lines;
            int4 v=sx[ij];
            float2 scale=sm[ij/2];
            #pragma unroll
            for(int h=0;h<Rows;h++){
                int p=dot<Split>(weight[h],v);
                float f=__fmul_rn(d[h],scale.x);
                acc[h][j]=__fmaf_rn(f,float(p),acc[h][j]);
                if constexpr(Kind==2)acc[h][j]=__fmaf_rn(b[h],scale.y,acc[h][j]);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<Rows;h++)if(h==0||r+h<M)reduce<Mask>(acc[h],lane,r+h,M,start,y);
}
template<int Kind> inline cudaError_t dispatch_shared(cudaStream_t s,int N,int M,
        const int4* x,const float2* xm,const int4* w,const float* wm,float* y,int variant) {
    switch(variant) {
#define VFEXP_SHARED(id,rows,mask,unroll,split,resident) \
    case id: shared_kernel<Kind,rows,mask,unroll,split,resident> \
        <<<dim3((M+8*rows-1)/(8*rows),N/8),256,0,s>>>(M,x,xm,w,wm,y);break
        VFEXP_SHARED(1,1,0,2,false,1);
        VFEXP_SHARED(2,1,7,2,false,1);
        VFEXP_SHARED(3,1,7,1,true,4);
        VFEXP_SHARED(4,2,0,2,false,1);
        VFEXP_SHARED(5,2,7,2,false,1);
        VFEXP_SHARED(6,2,7,1,true,3);
#undef VFEXP_SHARED
        default:return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
#endif
} // namespace detail
#if defined(__CUDACC__) || defined(__CUDA__)
inline cudaError_t launch_shared(cudaStream_t s,int N,int M,int kind,const int4* x,
         const float2* xm,const int4* w,const float* wm,float* y,int variant) {
    if(N<=0||N>64||N%8||M<=0||M>1048576||!x||!xm||!w||!wm||!y||
       (reinterpret_cast<std::uintptr_t>(x)&15u)||(reinterpret_cast<std::uintptr_t>(w)&15u)||
       (reinterpret_cast<std::uintptr_t>(xm)&7u)||(reinterpret_cast<std::uintptr_t>(wm)&(kind==2?7u:3u))||
       (reinterpret_cast<std::uintptr_t>(y)&3u))return cudaErrorInvalidValue;
    switch(kind){
        case 0:return detail::dispatch_shared<0>(s,N,M,x,xm,w,wm,y,variant);
        case 1:return detail::dispatch_shared<1>(s,N,M,x,xm,w,wm,y,variant);
        case 2:return detail::dispatch_shared<2>(s,N,M,x,xm,w,wm,y,variant);
        default:return cudaErrorInvalidValue;
    }
}
#endif
} // namespace vfexpandmath
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

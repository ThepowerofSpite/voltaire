#pragma once
// Transposed CTA order. Load weights for adjacent sample groups while they
// fit the local working set. Bias mode derives the exact int-to-float value
// via an integer DP4A seed in the middle of a unit-spaced binary32 binade.
#include "shared.cuh"
namespace vfexpandmath {
constexpr int last_bias_variant=6;
namespace detail {
constexpr int seed_bits=0x4b400000;
constexpr float seed_value=12582912.f;
#if defined(__CUDACC__) || defined(__CUDA__)
template<int Flavor> static __device__ __forceinline__ float as_float_dot(int4 a,int4 b) {
    if constexpr(Flavor==2) {
        int acc=__dp4a(a.w,b.w,seed_bits);
        acc=__dp4a(a.z,b.z,acc);
        acc=__dp4a(a.y,b.y,acc);
        acc=__dp4a(a.x,b.x,acc);
        return __fsub_rn(__int_as_float(acc),seed_value);
    } else return float(dot<Flavor==1>(a,b));
}
template<int Kind,int Rows,int Mask,int Unroll,int Flavor,int Resident>
static __global__ __launch_bounds__(256,Resident)
void bias_kernel(int M,const int4* __restrict__ x,const float2* __restrict__ xm,
                   const int4* __restrict__ w,const float* __restrict__ wm,float* __restrict__ y) {
    constexpr int count=tile*lines;
    __shared__ int4 sx[count];
    __shared__ float2 sm[count/2];
    int tid=threadIdx.x,lane=tid&31,start=int(blockIdx.x)*tile;
    int r=(int(blockIdx.y)*8+(tid>>5))*Rows;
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
                float p=as_float_dot<Flavor>(weight[h],v);
                float f=__fmul_rn(d[h],scale.x);
                acc[h][j]=__fmaf_rn(f,p,acc[h][j]);
                if constexpr(Kind==2)acc[h][j]=__fmaf_rn(b[h],scale.y,acc[h][j]);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<Rows;h++)if(h==0||r+h<M)reduce<Mask>(acc[h],lane,r+h,M,start,y);
}
template<int Kind,int Rows,int Mask,int Unroll,int Flavor,int Resident>
static __global__ __launch_bounds__(256,Resident)
void bias_kernel_push(int M,const int4* __restrict__ x,const float2* __restrict__ xm,
                      const int4* __restrict__ w,const float* __restrict__ wm,
                      float* __restrict__ y,float* __restrict__ peer) {
    constexpr int count=tile*lines;
    __shared__ int4 sx[count];
    __shared__ float2 sm[count/2];
    int tid=threadIdx.x,lane=tid&31,start=int(blockIdx.x)*tile;
    int r=(int(blockIdx.y)*8+(tid>>5))*Rows;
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
                float p=as_float_dot<Flavor>(weight[h],v);
                float f=__fmul_rn(d[h],scale.x);
                acc[h][j]=__fmaf_rn(f,p,acc[h][j]);
                if constexpr(Kind==2)acc[h][j]=__fmaf_rn(b[h],scale.y,acc[h][j]);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<Rows;h++)if(h==0||r+h<M)reduce_push<Mask>(acc[h],lane,r+h,M,start,y,peer);
}
template<int Kind> inline cudaError_t dispatch_bias(cudaStream_t s,int N,int M,
        const int4* x,const float2* xm,const int4* w,const float* wm,float* y,int variant,float* peer=nullptr) {
    if(peer&&variant==3){
        bias_kernel_push<Kind,2,7,1,0,3><<<dim3(N/8,(M+15)/16),256,0,s>>>(M,x,xm,w,wm,y,peer);
        return cudaPeekAtLastError();
    }
    switch(variant) {
#define VFEXP_BIAS(id,rows,mask,unroll,flavor,resident) \
    case id: bias_kernel<Kind,rows,mask,unroll,flavor,resident> \
        <<<dim3(N/8,(M+8*rows-1)/(8*rows)),256,0,s>>>(M,x,xm,w,wm,y);break
        VFEXP_BIAS(1,2,7,2,0,1);
        VFEXP_BIAS(2,2,7,1,1,3);
        VFEXP_BIAS(3,2,7,1,0,3);
        VFEXP_BIAS(4,2,7,1,2,3);
        VFEXP_BIAS(5,3,7,1,0,2);
        VFEXP_BIAS(6,3,7,1,2,2);
#undef VFEXP_BIAS
        default:return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
#endif
} // namespace detail
#if defined(__CUDACC__) || defined(__CUDA__)
inline cudaError_t launch_bias(cudaStream_t s,int N,int M,int kind,const int4* x,
         const float2* xm,const int4* w,const float* wm,float* y,int variant,float* peer=nullptr) {
    if(N<=0||N>64||N%8||M<=0||M>1048560||!x||!xm||!w||!wm||!y||
       (reinterpret_cast<std::uintptr_t>(x)&15u)||(reinterpret_cast<std::uintptr_t>(w)&15u)||
       (reinterpret_cast<std::uintptr_t>(xm)&7u)||(reinterpret_cast<std::uintptr_t>(wm)&(kind==2?7u:3u))||
       (reinterpret_cast<std::uintptr_t>(y)&3u))return cudaErrorInvalidValue;
    switch(kind){
        case 0:return detail::dispatch_bias<0>(s,N,M,x,xm,w,wm,y,variant,peer);
        case 1:return detail::dispatch_bias<1>(s,N,M,x,xm,w,wm,y,variant,peer);
        case 2:return detail::dispatch_bias<2>(s,N,M,x,xm,w,wm,y,variant,peer);
        default:return cudaErrorInvalidValue;
    }
}
#endif
} // namespace vfexpandmath
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

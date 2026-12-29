#pragma once
#include <cuda_runtime.h>
#include <cmath>
namespace vflink {
using U=unsigned;
constexpr int cols=2048;
constexpr U mask=0x0fffffffu;
static __host__ __device__ __forceinline__ U digit(U x,U base){
    U t=(x&0x7fffffffu)-base;
    return t<0x08000000u?t|((x>>4)&0x08000000u):mask;
}
static __host__ __device__ __forceinline__ U recover(U y,U base){
    return ((y&0x07ffffffu)+base)|((y&0x08000000u)<<4);
}
// 8 values per thread in one row, over a 256-thread block.
// Each plane carries a full aligned 1,024-byte run.
static __global__ void compress(const float* __restrict__ in,U* dst,U base){
    int n=blockIdx.x,t=threadIdx.x;
    U q[8];
    #pragma unroll
    for(int k=0;k<8;++k)q[k]=digit(__float_as_uint(in[n*cols+t+256*k]),base);
    #pragma unroll
    for(int k=0;k<7;++k)dst[(n*7+k)*256+t]=(q[k]>>(4*k))|(q[k+1]<<(28-4*k));
}
static __device__ __forceinline__ void decode(const U* codes,const float* fallback,U base,int n,int t,float (&out)[8]){
    U w[7];
    #pragma unroll
    for(int k=0;k<7;++k)w[k]=__ldg(codes+(n*7+k)*256+t);
    #pragma unroll
    for(int k=0;k<8;++k){
        U z;
        if(k==0)z=w[0]&mask;
        else if(k==7)z=w[6]>>4;
        else z=__funnelshift_r(w[k-1],w[k],32-4*k)&mask;
        float x=__uint_as_float(recover(z,base));
        if(z==mask)x=__ldg(fallback+n*cols+t+256*k);
        out[k]=x;
    }
}
struct Input{
    const float* parts[2];
    const float* shared;
    const float* gate;
    const float* coeff;
    float* residual;
};
static __device__ __forceinline__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
template<bool FF>
static __device__ __forceinline__ void add(Input a,int n,int k,float v){
    if constexpr(FF)v=fmaf(a.shared[n*cols+k],sigmoid(a.gate[n]),v);
    #pragma unroll
    for(int i=0;i<4;++i){
        int m=(n*4+i)*cols+k;
        a.residual[m]=fmaf(a.coeff[n*4+i],v,a.residual[m]);
    }
}
template<bool FF>
static __global__ void ordinary(const float* __restrict__ p0,const float* __restrict__ p1,
        const float* __restrict__ shared,const float* __restrict__ gate,
        const float* __restrict__ coeff,float* __restrict__ r){
    int j=blockIdx.x*256+threadIdx.x,n=j/cols,k=j&(cols-1);
    float v=p0[j]+p1[j];
    if constexpr(FF)v=fmaf(shared[j],sigmoid(gate[n]),v);
    #pragma unroll
    for(int i=0;i<4;++i){
        int m=(n*4+i)*cols+k;
        r[m]=fmaf(coeff[n*4+i],v,r[m]);
    }
}
template<bool FF>
static __global__ void vectorized(Input a){
    int j=blockIdx.x*256+threadIdx.x,n=j/512,k=j&511;
    float4 v=reinterpret_cast<const float4*>(a.parts[0])[j];
    float4 z=reinterpret_cast<const float4*>(a.parts[1])[j];
    v.x+=z.x;v.y+=z.y;v.z+=z.z;v.w+=z.w;
    if constexpr(FF){
        auto t=reinterpret_cast<const float4*>(a.shared)[j];float u=sigmoid(a.gate[n]);
        v.x=fmaf(t.x,u,v.x);v.y=fmaf(t.y,u,v.y);v.z=fmaf(t.z,u,v.z);v.w=fmaf(t.w,u,v.w);
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        int m=(n*4+i)*512+k;
        float c=a.coeff[n*4+i];auto* p=reinterpret_cast<float4*>(a.residual)+m;
        auto t=*p;
        *p=make_float4(fmaf(c,v.x,t.x),fmaf(c,v.y,t.y),fmaf(c,v.z,t.z),fmaf(c,v.w,t.w));
    }
}
template<bool FF,int Rank,bool Packed>
static __global__ void grouped(Input a,const U* codes,U base){
    int n=blockIdx.x,t=threadIdx.x;
    float remote[8];
    if constexpr(Packed)decode(codes,a.parts[1-Rank],base,n,t,remote);
    else {
        #pragma unroll
        for(int k=0;k<8;++k)remote[k]=a.parts[1-Rank][n*cols+t+256*k];
    }
    #pragma unroll
    for(int k=0;k<8;++k){
        int j=t+k*256;
        float x=a.parts[Rank][n*cols+j];
        float v=Rank?remote[k]+x:x+remote[k];
        add<FF>(a,n,j,v);
    }
}
static __global__ void inspect(const U* codes,const float* raw,U base,U* bad){
    int n=blockIdx.x,t=threadIdx.x;
    float x[8];decode(codes,raw,base,n,t,x);
    #pragma unroll
    for(int k=0;k<8;++k){
        U v=__float_as_uint(raw[n*cols+t+256*k]);
        if(__float_as_uint(x[k])!=v)atomicAdd(bad,1u);
        if(digit(v,base)==mask)atomicAdd(bad+2,1u);
    }
}
} // namespace vflink
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

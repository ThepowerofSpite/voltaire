#pragma once
#include "mm.cuh"
#include <math_constants.h>
namespace vf {
inline __device__ void max_pair(float& v,int& i) {
    #pragma unroll
    for(int d=16;d;d>>=1){
        float a=__shfl_xor_sync(0xffffffffu,v,d);
        int j=__shfl_xor_sync(0xffffffffu,i,d);
        if(a>v||(a==v&&j<i)){i=j;v=a;}
    }
}
static __global__ void top8(const float* x,int* ids,float* w){
    int row=blockIdx.x,l=threadIdx.x;
    float a[8],v[8];
    bool taken[8]={};
    #pragma unroll
    for(int r=0;r<8;r++){float val=x[row*256+l+r*32];a[r]=isnan(val)?-CUDART_INF_F:val;}
    float z=0.f,hi=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        float best=-CUDART_INF_F;int k=256;
        #pragma unroll
        for(int i=0;i<8;i++){
            int id=l+32*i;
            if(!taken[i]&&(a[i]>best||(a[i]==best&&id<k))){k=id;best=a[i];}
        }
        max_pair(best,k);
        if(k>=256)k=j;
        if(!l)ids[row*8+j]=k;
        #pragma unroll
        for(int i=0;i<8;i++)if(k==l+32*i){taken[i]=true;a[i]=-CUDART_INF_F;}
        if(j==0)hi=best;
        v[j]=isfinite(best-hi)?expf(best-hi):0.f;z+=v[j];
    }
    #pragma unroll
    for(int j=0;j<8;j++)if(l==j)w[row*8+j]=z>0.f?(v[j]/z):0.125f;
}
static __global__ void swiglu(float* g,const float* u){
    int i=blockIdx.x*blockDim.x+threadIdx.x;float a=g[i];g[i]=(a*sigmoid(a))*u[i];
}
static __global__ void weight8(const float* x,const float* w,float* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=i/2048,l=i&2047;
    float a=0.f;
    #pragma unroll
    for(int r=0;r<8;r++)a=fmaf(x[(n*8+r)*2048+l],w[n*8+r],a);
    y[i]=a;
}
static __global__ void weight8_push(const float* __restrict__ x,const float* __restrict__ w,
                                    float* __restrict__ y,float* __restrict__ peer){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=i/2048,l=i&2047;
    float a=0.f;
    #pragma unroll
    for(int r=0;r<8;r++)a=fmaf(x[(n*8+r)*2048+l],w[n*8+r],a);
    y[i]=a;
    peer[i]=a;
}
static __global__ void add_shared(float* dst,float* shared,const float* gate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float x=shared[i]*sigmoid(gate[i/2048]);shared[i]=x;dst[i]+=x;
}
static __global__ void last(int T,int D,const float* x,float* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x,b=i/D;
    y[i]=x[i+(b+1)*(T-1)*D];
}
template<bool first>
static __global__ void argmax(const float* x,int* idx,float* val,int* out){
    __shared__ int ids[8];__shared__ float values[8];
    int l=threadIdx.x&31,r=threadIdx.x>>5,b=blockIdx.y;
    int i=first?blockIdx.x*256+threadIdx.x:threadIdx.x;
    float a=-CUDART_INF_F;int k=248320;
    for(;i<(first?248320:128);i+=blockDim.x*gridDim.x){
        int q=first?i:idx[b*128+i];float v=first?x[b*248320+i]:val[b*128+i];
        if(v>a||(v==a&&q<k)){a=v;k=q;}
    }
    max_pair(a,k);
    if(!l){ids[r]=k;values[r]=a;}
    __syncthreads();
    if(!r){
        a=l<8?values[l]:-CUDART_INF_F;k=l<8?ids[l]:248320;
        max_pair(a,k);
        if(!l){
            if constexpr(first){idx[b*128+blockIdx.x]=k;val[b*128+blockIdx.x]=a;}
            else out[b]=k;
        }
    }
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

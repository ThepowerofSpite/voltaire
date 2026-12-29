#pragma once
#include "ops.cuh"
namespace vf { namespace route {
// A higher finite float wins. Equal scores favor the earlier expert.
// Treat either signed zero identically. Exact selection uses finite inputs.
__device__ __forceinline__ float clean_score(float a){
    return isnan(a)?-CUDART_INF_F:a;
}
__device__ __forceinline__ unsigned ordered(float a){
    a=clean_score(a);
    unsigned u=a==0.f?0u:__float_as_uint(a);
    return (u&0x80000000u)?~u:(u^0x80000000u);
}
__device__ __forceinline__ unsigned long long priority(float a,int i){
    return (static_cast<unsigned long long>(ordered(a))<<32)|unsigned(255-i);
}
__device__ __forceinline__ bool first(float a,int i,float b,int j){
    return a>b||(a==b&&i<j);
}
__device__ __forceinline__ void commit(int row,const float* x,const int* win,int* ids,float* w){
    if(threadIdx.x<8){
        // Match the original row order, including the normalization.
        float v[8],sum=0.f,hi=x[win[0]];
        #pragma unroll
        for(int i=0;i<8;i++){v[i]=expf(x[win[i]]-hi);sum+=v[i];}
        int j=threadIdx.x;ids[8*row+j]=win[j];w[8*row+j]=v[j]/sum;
    }
}
// Eight shared 64-bit maxima. Only one thread per warp updates the current
// maximum. A new slot for each round avoids a reset between competing CTAs.
template<bool all> static __global__ void atomic_route(const float* input,int* ids,float* w){
    int t=threadIdx.x,row=blockIdx.x;
    const float* x=input+256*row;
    float f=clean_score(x[t]);
    __shared__ unsigned long long high[8];
    __shared__ int winner[8];
    if(t<8)high[t]=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<8;j++){
        if constexpr(all)atomicMax(high+j,priority(f,t));
        else{
            float best=warpMax(f);
            unsigned keep=__ballot_sync(0xffffffffu,f==best);
            if((t&31)==__ffs(keep)-1)atomicMax(high+j,priority(f,t));
        }
        __syncthreads();
        int id=255-int(unsigned(high[j]));
        if(t==j)winner[j]=id;
        if(t==id)f=-CUDART_INF_F;
    }
    __syncthreads();
    commit(row,x,winner,ids,w);
}
// Parallel ranks from independent comparisons. At most eight winners per
// 32-expert group can belong to the final top eight.
static __global__ void rank_route(const float* input,int* ids,float* w){
    int t=threadIdx.x,row=blockIdx.x,k=t&31;
    const float* x=input+256*row;
    float f=clean_score(x[t]);int order=0;
    __shared__ int chosen[64],winners[8];
    __shared__ float score[64];
    #pragma unroll
    for(int j=0;j<32;j++){
        float a=__shfl_sync(0xffffffffu,f,j);
        order+=first(a,j,f,k);
    }
    if(order<8){
        int i=(t/32)*8+order;chosen[i]=t;score[i]=f;
    }
    __syncthreads();
    if(t<64){
        float a=score[t];int p=chosen[t],rank=0;
        #pragma unroll 8
        for(int j=0;j<64;j++)rank+=first(score[j],chosen[j],a,p);
        if(rank<8)winners[rank]=p;
    }
    __syncthreads();commit(row,x,winners,ids,w);
}
// One parallel rank per expert. Use the full warp to add eight per-lane
// counts rather than sorting by score. Simpler to verify, but more traffic.
static __global__ void rank_all(const float* input,int* ids,float* w){
    int t=threadIdx.x,row=blockIdx.x;
    const float* x=input+256*row;
    __shared__ float pool[256];__shared__ int win[8];
    float a=clean_score(x[t]);pool[t]=a;__syncthreads();
    int r0=0,r1=0,r2=0,r3=0;
    #pragma unroll 8
    for(int j=0;j<256;j+=4){
        r0+=first(pool[j],j,a,t);r1+=first(pool[j+1],j+1,a,t);
        r2+=first(pool[j+2],j+2,a,t);r3+=first(pool[j+3],j+3,a,t);
    }
    int rank=r0+r1+r2+r3;
    if(rank<8)win[rank]=t;
    __syncthreads();commit(row,x,win,ids,w);
}
inline void launch(cudaStream_t s,int N,const float* x,int* ids,float* w,int mode){
    switch(mode){
    case 0:top8<<<N,32,0,s>>>(x,ids,w);break;
    case 1:atomic_route<false><<<N,256,0,s>>>(x,ids,w);break;
    case 2:atomic_route<true><<<N,256,0,s>>>(x,ids,w);break;
    case 3:rank_route<<<N,256,0,s>>>(x,ids,w);break;
    case 4:rank_all<<<N,256,0,s>>>(x,ids,w);break;
    default:throw std::runtime_error("invalid route mode");
    }
}
} }

// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

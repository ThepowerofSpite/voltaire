#pragma once
// Direct packed matrix products for the VoltaFlow text decoder on sm_70.
// Weight rows are the GGUF payload in place. Every warp computes an output row
// for a fixed tile of requests. No dependency on the reference engine.
#include "model.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
namespace vf {
inline void check(cudaError_t e,const char* where){
    if(e!=cudaSuccess)throw std::runtime_error(string(where)+" "+cudaGetErrorString(e));
}
inline __device__ float warpSum(float x){
    #pragma unroll
    for(int j=16;j;j>>=1)x+=__shfl_xor_sync(0xffffffffu,x,j);
    return x;
}
inline __device__ float warpMax(float x){
    #pragma unroll
    for(int j=16;j;j>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,j));
    return x;
}
inline __device__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
struct QuantRow{float d;int q[8];};
inline thread_local QuantRow* tmpq=nullptr;
inline thread_local size_t tmpcount=0;
inline void bind_q(void* ptr,size_t nbytes){tmpq=(QuantRow*)ptr;tmpcount=nbytes/sizeof(QuantRow);}
inline size_t mm_bytes(int maxN){return size_t(maxN)*512*sizeof(QuantRow);}
static __global__ void aq(const float* __restrict__ x,QuantRow* __restrict__ y,int groups){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if((i>>5)>=groups)return;
    float f=x[i],a=warpMax(fabsf(f));
    float d=a/127.f;
    int v=a==0?0:int(roundf(f/d));
    if(!(i&31))y[i>>5].d=__half2float(__float2half_rn(d));
    ((signed char*)y[i>>5].q)[i&31]=(signed char)v;
}
inline __device__ uint32_t read4(const Byte* u){
    auto p=(const uint16_t*)u;
    return uint32_t(p[0])|(uint32_t(p[1])<<16);
}
inline __device__ float halfat(const Byte* p){return __half2float(*(const half*)p);}
inline __device__ int iqtable(uint32_t code){
    // Signed 16-level nonuniform alphabet, four simultaneous lookups.
    uint32_t sel=(code&7)|((code>>4)&0x70)|((code>>8)&0x700)|((code>>12)&0x7000);
    uint32_t lo=__byte_perm(0xbfad9881u,0xf6eaddcfu,sel);
    uint32_t hi=__byte_perm(0x26190d01u,0x71594535u,sel);
    uint32_t mask=((code&0x08080808u)>>3)*255u;
    return int((lo&~mask)|(hi&mask));
}
template<int type>
static __device__ __forceinline__ float packed8(const Byte* p,const QuantRow* a,int l){
    // l owns eight columns. Reuse packed low and high halves on the same thread.
    if constexpr(type==8){
        int g=l>>2,b=(l&3)*2;
        const Byte* q=p+34*g;
        int v=__dp4a((int)read4(q+2+b*4),a[g].q[b],0);
        v=__dp4a((int)read4(q+6+b*4),a[g].q[b+1],v);
        return halfat(q)*a[g].d*v;
    }else if constexpr(type==12||type==13){
        int pair=l>>3,b=l&7;
        const Byte* s=p+4;
        uint32_t q=read4(p+(type==13?48:16)+l*4);
        uint32_t bits=type==13?read4(p+16+b*4):0u;
        float z=0.f,y=0.f;
        #pragma unroll
        for(int j=0;j<2;j++){
            int g=2*pair+j;
            int sc=(g<4)?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            int mn=(g<4)?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            unsigned w=(q>>(4*j))&0x0f0f0f0fu;
            if constexpr(type==13)w|=((bits>>g)&0x01010101u)<<4;
            int x=a[g].q[b];
            z+=a[g].d*(__dp4a(int(w),x,0)*sc);
            y+=a[g].d*(__dp4a(0x01010101,x,0)*mn);
        }
        return halfat(p)*z-halfat(p+2)*y;
    }else if constexpr(type==14){
        int block=l>>4,pair=(l>>3)&1,b=l&7;
        uint32_t q=read4(p+4*l),bits=read4(p+128+block*32+b*4);
        float z=0.f;
        #pragma unroll
        for(int j=0;j<2;j++){
            int g=block*4+pair+2*j;
            int sc=int((int8_t)p[192+2*g+(b>>2)]);
            uint32_t w=((q>>(4*j))&0x0f0f0f0fu)|(((bits>>(2*pair+4*j))&0x03030303u)<<4);
            int x=a[g].q[b];
            z+=a[g].d*(__dp4a(int(w),x,__dp4a(int(0xe0e0e0e0u),x,0))*sc);
        }
        return halfat(p+208)*z;
    }else{
        static_assert(type==23);
        int g=l>>2,b=l&3;
        int m=((p[4+(g>>1)]>>(4*(g&1)))&15)|(((*(const uint16_t*)(p+2)>>(2*g))&3)<<4);
        uint32_t q=read4(p+8+l*4);
        int v=__dp4a(iqtable(q),a[g].q[b],0);
        v=__dp4a(iqtable(q>>4),a[g].q[b+4],v);
        return halfat(p)*a[g].d*(v*(m-32));
    }
}
template<int type,int tile>
static __global__ __launch_bounds__(128) void quant_mm(int N,int K,int M,const QuantRow* __restrict__ x,
                                 const Byte* __restrict__ w,float* __restrict__ out){
    constexpr int size=type==8?272:type==12?144:type==13?176:type==14?210:136;
    int r=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31,t0=blockIdx.y*tile;
    if(r>=M)return;
    float acc[tile]={};
    for(int z=0;z<K/256;z++){
        const Byte* p=w+(size_t(r)*(K/256)+z)*size;
        #pragma unroll
        for(int j=0;j<tile;j++){
            int t=t0+j;
            if(t<N)acc[j]+=packed8<type>(p,x+(t*(K/256)+z)*8,l);
        }
    }
    #pragma unroll
    for(int j=0;j<tile;j++){
        float a=warpSum(acc[j]);
        if(!l&&t0+j<N)out[(t0+j)*M+r]=a;
    }
}
template<int type,int tile>
static __global__ __launch_bounds__(128) void scalar_mm(int N,int K,int M,const float* __restrict__ x,
                               const void* __restrict__ weights,float* __restrict__ out){
    int r=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31,t0=blockIdx.y*tile;
    if(r>=M)return;
    float a[tile]={};
    for(int k=l;k<K;k+=32){
        int i=r*K+k;
        float v;
        if constexpr(type==30)v=__uint_as_float(unsigned(((const uint16_t*)weights)[i])<<16);
        else if constexpr(type==1)v=__half2float(((const half*)weights)[i]);
        else v=((const float*)weights)[i];
        #pragma unroll
        for(int j=0;j<tile;j++)if(t0+j<N)a[j]=fmaf(x[(t0+j)*K+k],v,a[j]);
    }
    #pragma unroll
    for(int j=0;j<tile;j++){
        float v=warpSum(a[j]);if(!l&&t0+j<N)out[(t0+j)*M+r]=v;
    }
}
template<int Tile> inline void multiply(cudaStream_t stream,int N,int K,int M,const float* x,const void* w,int type,float* out){
    dim3 grid((M+3)/4,(N+Tile-1)/Tile);
    switch(type){
#define VF_PLAIN(t) case t: scalar_mm<t,Tile><<<grid,128,0,stream>>>(N,K,M,x,w,out);return
        VF_PLAIN(0); VF_PLAIN(1); VF_PLAIN(30);
#undef VF_PLAIN
    }
    int groups=N*(K/32);
    require(K%256==0&&tmpq&&size_t(groups)<=tmpcount,"matmul scratch");
    aq<<<(groups+7)/8,256,0,stream>>>(x,tmpq,groups);
    switch(type){
#define VF_QUANT(t) case t: quant_mm<t,Tile><<<grid,128,0,stream>>>(N,K,M,tmpq,(const Byte*)w,out);return
        VF_QUANT(8); VF_QUANT(12); VF_QUANT(13); VF_QUANT(14); VF_QUANT(23);
#undef VF_QUANT
    }
    throw std::runtime_error("unsupported packed projection type "+std::to_string(type));
}
using MMExtension=bool(*)(cudaStream_t,int,int,int,const float*,const void*,int,float*);
inline thread_local MMExtension before_mm=nullptr;
inline void mm(cudaStream_t s,int n,int k,int m,const float* x,const void* w,int t,float* y){
    if(before_mm&&before_mm(s,n,k,m,x,w,t,y))return;
    require(n>0&&k>0&&m>0&&x&&w&&y,"projection argument");
    if(n==1)multiply<1>(s,n,k,m,x,w,t,y);
    else if(n==2)multiply<2>(s,n,k,m,x,w,t,y);
    else multiply<4>(s,n,k,m,x,w,t,y);
}
inline void mat(cudaStream_t s,int n,const float* x,const Weight& w,float* y){
    require(w.l==1,"wrong matrix rank");
    mm(s,n,w.k,w.m,x,w.dev,w.type,y);
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

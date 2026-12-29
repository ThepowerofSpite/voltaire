#pragma once
#include "../hc/transpose.cuh"
#include "lane.hpp"

namespace hc56 {
using vf::QuantRow;
using vf::Byte;
struct Read {
    const QuantRow* a;
    const Byte* w;
    __device__ __forceinline__ Eight weight(int panel,int lane) const {
        const auto p=vfhc::transposed::ordinary(w,panel,lane);
        return {p.d,p.q.x,p.q.y};
    }
    __device__ __forceinline__ Eight activation(int group,int lane) const {
        const auto& v=a[group+(lane>>2)];
        const int b=(lane&3)*2;
        // QuantRow stride is 36 bytes. A pair of ints need not be 8-byte aligned.
        return {v.d,v.q[b],v.q[b+1]};
    }
    __device__ __forceinline__ int dot(Eight x,Eight y) const {
        return __dp4a(x.hi,y.hi,__dp4a(x.lo,y.lo,0));
    }
    __device__ __forceinline__ float mul(float a,float b) const {return __fmul_rn(a,b);}
    __device__ __forceinline__ float madd(float a,float b,float c) const {return __fmaf_rn(a,b,c);}
};

template<int Rows>
static __global__ void lower56(const QuantRow* __restrict__ a,const Byte* __restrict__ w,
                               float* __restrict__ lo){
    int lane=threadIdx.x&31, row=blockIdx.x*4+(threadIdx.x>>5)*Rows, n0=blockIdx.y*4;
    float sum[Rows][4]={};
    lower_lane<Rows>(Read{a,w},row,n0,lane,sum);
    #pragma unroll
    for(int j=0;j<Rows;++j){
        float v=vfhc::transposed::fold<4>(sum[j]);
        if(!(lane&7))lo[(n0+token<4>(lane))*down+row+j]=v;
    }
}

template<int Tile>
struct Collapse {
    const float* z;
    int n,j,lane;
    float sum;
    __device__ __forceinline__ void operator()(int k,const float (&scores)[Tile]){
        // All lanes participate in every shuffle, including non-owners.
        float gate_sum=vfhc::transposed::fold<Tile>(scores);
        if(!(lane&(32/Tile-1))){
            float gate=vfhc::detail::sigmoid(gate_sum);
            sum=__fmaf_rn(z[n*8192+k*width+j],gate,sum);
        }
    }
};
template<int Tile>
static __global__ void upper56(const QuantRow* __restrict__ h,const Byte* __restrict__ w,
                               const float* __restrict__ z,float* __restrict__ mixed){
    int lane=threadIdx.x&31, j=blockIdx.x*4+(threadIdx.x>>5), n0=blockIdx.y*Tile;
    const int n=n0+token<Tile>(lane);
    Collapse<Tile> collapse{z,n,j,lane,0.f};
    upper_lane<Tile>(Read{h,w},j,n0,lane,collapse);
    if(!(lane&(32/Tile-1)))mixed[n*width+j]=.25f*collapse.sum;
}

// IDs are local to this experiment. Zero always uses the existing N=56 path.
inline void lower(cudaStream_t s,int rows,const QuantRow* q,const Byte* d,float* lo){
    const dim3 grid(down/4,N/4);
    if(rows==2)lower56<2><<<grid,64,0,s>>>(q,d,lo);
    else if(rows==1)lower56<1><<<grid,128,0,s>>>(q,d,lo);
    else vfhc::transposed::low_launch<false,4,4>(s,N,q,d,lo);
}
inline void upper(cudaStream_t s,int tile,const QuantRow* h,const Byte* u,const float* z,float* out){
    if(tile==8)upper56<8><<<dim3(width/4,N/8),128,0,s>>>(h,u,z,out);
    else if(tile==4)upper56<4><<<dim3(width/4,N/4),128,0,s>>>(h,u,z,out);
    else vfhc::transposed::high_launch<false,8>(s,N,h,u,z,out,true);
}
struct Workspace {
    float *z,*lo;
    QuantRow *q,*h;
    explicit Workspace(float* p):z(p),lo(p+16384*N),q(reinterpret_cast<QuantRow*>(p+8192*N)),
        h(reinterpret_cast<QuantRow*>(lo+down*N)){}
};
inline void mix(cudaStream_t s,int n,vfhc::HC w,const float* x,float* mixed,float* coeff,
                float* scratch,int rows,int tile){
    if(n!=N || !coeff || w.down_type!=8 || w.up_type!=8 || (!rows&&!tile)){
        vfhc::transpose_mix(s,n,w,x,mixed,coeff,scratch);
        return;
    }
    Workspace b(scratch);
    vfhc::accelerated::start<<<4*N,512,0,s>>>(x,w.norm,b.z,b.q);
    lower(s,rows,b.q,static_cast<const Byte*>(w.down),b.lo);
    vfhc::accelerated::intermediate<<<N,64,0,s>>>(b.lo,b.h,coeff);
    upper(s,tile,b.h,static_cast<const Byte*>(w.up),b.z,mixed);
}
} // namespace hc56
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

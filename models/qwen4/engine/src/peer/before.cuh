#pragma once
#include "../tensor.cuh"
namespace before {
constexpr int K=2048,M=2048;
using vf::Byte;
// Exact re-encoding of the finite result of tensor::prepare_x<true>.
// A nonzero finite FP16 scale implies normal FP32 d, hence |q| <= 127.
// If d is subnormal the rounded q can exceed 127, but the FP16 scale
// necessarily vanishes. Only the sign survives the native multiplication.
// The -128 code preserves that sign and roundf(-small) == negative zero.
static __global__ void pack(const float* in,half* out,signed char* code,half* scale){
    int j=blockIdx.x*256+threadIdx.x;
    float x=in[j],a=vf::warpMax(fabsf(x)),d=a/127.f;
    float q=a==0.f?0.f:roundf(x/d);
    half s=__float2half_rn(d);
    code[j]=(q==0.f||__half_as_ushort(s)==0)?
        ((__float_as_uint(q)>>31)?-128:0):static_cast<signed char>(int(q));
    if(!(threadIdx.x&31))scale[j/32]=s;
    out[j]=__float2half_rn(q*__half2float(s));
}
static __global__ void unpack(const signed char* code,const half* scale,half* x){
    int j=blockIdx.x*256+threadIdx.x;
    int v=int(code[j]);
    float q=v==-128?-0.f:float(v);
    x[j]=__float2half_rn(q*__half2float(scale[j/32]));
}
inline void materialize(cudaStream_t s,int type,const Byte* w,half* dst){
    constexpr int P=M*K;
    if(type==13)vf::tensor::unroll<13><<<P/256,256,0,s>>>(w,dst,P);
    else if(type==14)vf::tensor::unroll<14><<<P/256,256,0,s>>>(w,dst,P);
    else vf::require(false,"unsupported test layer");
}
inline void dot(cudaStream_t s,int n,const half* x,const half* w,float* y){
    vf::tensor::gemm<64><<<dim3(M/64,n/64),128,0,s>>>(n,K,M,x,w,y);
}
template<int rows>
static __global__ __launch_bounds__(128) void duplicate(int N,int K,int M,
                  const half* __restrict__ x,const half* __restrict__ w,float* __restrict__ out,float* __restrict__ peer){
    using namespace nvcuda;
    constexpr int sub=rows/32;
    int r0=blockIdx.y*rows,c0=blockIdx.x*64,l=threadIdx.x,warp=l/32;
    int wr=(warp>>1)*rows/2,wc=(warp&1)*32;
    __shared__ __align__(32) half sh[(rows+64)*40];
    auto* a=sh;auto* b=sh+rows*40;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[sub][2];
    #pragma unroll
    for(int h=0;h<sub;h++){
        #pragma unroll
        for(int j=0;j<2;j++)wmma::fill_fragment(acc[h][j],0.f);
    }
    for(int k=0;k<K;k+=32){
        int c=(l&3)*8;
        #pragma unroll
        for(int t=0;t<rows;t+=32){
            int i=(l>>2)+t;
            uint4 v=make_uint4(0,0,0,0);
            if(r0+i<N)v=*(const uint4*)(x+(r0+i)*K+k+c);
            *(uint4*)(a+i*40+c)=v;
        }
        #pragma unroll
        for(int t=0;t<64;t+=32){
            int i=(l>>2)+t;
            uint4 v=make_uint4(0,0,0,0);
            if(c0+i<M)v=*(const uint4*)(w+(c0+i)*K+k+c);
            *(uint4*)(b+i*40+c)=v;
        }
        __syncthreads();
        #pragma unroll
        for(int i=0;i<32;i+=16){
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> A[sub];
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> B[2];
            #pragma unroll
            for(int h=0;h<sub;h++)wmma::load_matrix_sync(A[h],a+(wr+16*h)*40+i,40);
            #pragma unroll
            for(int j=0;j<2;j++)wmma::load_matrix_sync(B[j],b+(wc+16*j)*40+i,40);
            #pragma unroll
            for(int h=0;h<sub;h++){
                #pragma unroll
                for(int j=0;j<2;j++)wmma::mma_sync(acc[h][j],A[h],B[j],acc[h][j]);
            }
        }
        __syncthreads();
    }
    // Full 64x64 tiles only. Never change the K reduction or output type.
    int origin=r0*M+c0;
    #pragma unroll
    for(int h=0;h<sub;h++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int dst=origin+(wr+16*h)*M+wc+16*j;
            wmma::store_matrix_sync(out+dst,acc[h][j],M,wmma::mem_row_major);
            wmma::store_matrix_sync(peer+dst,acc[h][j],M,wmma::mem_row_major);
        }
    }
}
} // namespace before
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

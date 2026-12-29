#pragma once
#include "expand.cuh"
#include <mma.h>
#ifdef VF_PROMPT_LAB
#include "dense/plan.cuh"
#include "hc31.cuh"
#endif

namespace vf {
namespace tensor {
// Streaming materialization for the prompt. One dense matrix at a time.
// Packed integer products remain available for small batches and baselines.
// mode 1 rounds a Q8 activation grid to half. Mode 2 takes FP16 directly.
constexpr size_t max_w=12288ull*2048;
inline size_t bytes(int n){return sizeof(half)*(max_w+size_t(n)*16384);}
inline thread_local half* buf=nullptr;
inline thread_local int mode=0,minimum=32;
inline thread_local size_t capacity=0;
template<bool quant>
static __global__ void prepare_x(const float* src,half* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float f=src[i];
    if constexpr(quant){
        float a=warpMax(fabsf(f)),d=a/127.f;
        float code=a==0.f?0.f:roundf(f/d);
        f=code*__half2float(__float2half_rn(d));
    }
    out[i]=__float2half_rn(f);
}
template<int t>
static __global__ void unroll(const Byte* p,half* dst,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n)return;
    float y;
    if constexpr(t==0)y=((const float*)p)[i];
    else if constexpr(t==30)y=__uint_as_float(unsigned(((const uint16_t*)p)[i])<<16);
    else if constexpr(t>=expand::tag){
        int q=int(((const int8_t*)p)[i]);
        auto* meta=(const float*)(p+n);
        if constexpr(t==expand::tag+12||t==expand::tag+13){
            auto ab=((const float2*)meta)[i/32];
            y=fmaf(ab.x,float(q),ab.y);
        }else y=meta[t==expand::tag+14?i/16:i/32]*q;
    }else{
        auto v=expand::unpack<t>(p,i);
        y=fmaf(v.a,float(v.q),v.b);
    }
    dst[i]=__float2half_rn(y);
}
// 128 threads, four warp tiles. Natural weight rows are the columns of B.
template<int rows>
static __global__ __launch_bounds__(128) void gemm(int N,int K,int M,
                  const half* __restrict__ x,const half* __restrict__ w,float* __restrict__ out){
    using namespace nvcuda;
    constexpr int sub=rows/32;
    int r0=blockIdx.y*rows,c0=blockIdx.x*64,l=threadIdx.x,warp=l/32;
    int wr=(warp>>1)*rows/2,wc=(warp&1)*32;
    __shared__ __align__(32) half sh[(rows+64)*40];
    __shared__ __align__(32) float rem[rows*64];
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
    bool edge=r0+rows>N||c0+64>M||(M%8!=0);
    float* ptr=edge?rem:out+r0*M+c0;
    int stride=edge?64:M;
    #pragma unroll
    for(int h=0;h<sub;h++){
        #pragma unroll
        for(int j=0;j<2;j++)wmma::store_matrix_sync(ptr+(wr+16*h)*stride+wc+16*j,
                                    acc[h][j],stride,wmma::mem_row_major);
    }
    if(edge){
        __syncthreads();
        for(int i=l;i<rows*64;i+=128){
            int row=r0+i/64,col=c0+i%64;
            if(row<N&&col<M)out[row*M+col]=rem[i];
        }
    }
}
inline bool apply(cudaStream_t s,int N,int K,int M,const float* src,const void* data,int t,float* dst){
    if(!mode||N<minimum||M<32||K>8192||size_t(K)*M>max_w)return false;
    require(buf&&K%256==0&&size_t(K)*N<=capacity,"tensor matrix scratch");
    half* x=buf+max_w;
    if(mode==1&&t!=0&&t!=1&&t!=30)prepare_x<true><<<N*K/256,256,0,s>>>(src,x);
    else prepare_x<false><<<N*K/256,256,0,s>>>(src,x);
    const half* w=buf;
    switch(t){
#define VF_TC_CASE(tag) case tag:unroll<tag><<<M*K/256,256,0,s>>>((const Byte*)data,buf,K*M);break
        VF_TC_CASE(0);VF_TC_CASE(30);
        VF_TC_CASE(8);VF_TC_CASE(12);VF_TC_CASE(13);VF_TC_CASE(14);VF_TC_CASE(23);
        VF_TC_CASE(1108);VF_TC_CASE(1112);VF_TC_CASE(1113);VF_TC_CASE(1114);VF_TC_CASE(1123);
        case 1:w=(const half*)data;break;
        default:throw std::runtime_error("tensor format");
#undef VF_TC_CASE
    }
#ifdef VF_PROMPT_LAB
    // Only mix() can request and immediately consume this rank-local padded result.
    if(N==512 && K==8192 && M==260 && w==buf && vfplan::active(vfplan::dense)
       && vfplan::ctx && vfplan::ctx->use_wide && vfplan::ctx->wide_request==dst){
        auto* c=vfplan::ctx;
        require(c->padded && !c->wide_ready,"HC wide context");
        if(c->reference){
            require(vfplan::multiply(s,N,K,M,x,w,buf,c->reference),"HC reference");
            vf::check(cudaMemsetAsync(c->padded,0xff,512*272*sizeof(float),s),"poison HC padded output");
            vf::check(cudaMemsetAsync(dst,0xff,512*260*sizeof(float),s),"poison HC output");
            vf::check(cudaMemsetAsync(buf+260*K,0xff,12*K*sizeof(half),s),"poison unused padding");
        }
        vfhc31::kernel<32,64,64,8,1,260><<<dim3(16,5),128,0,s>>>(x,w,c->padded);
        ++c->wide_calls;
        c->wide_ready=true;
        if(c->reference){
            vfplan::trim<<<130,256,0,s>>>(N,(const float4*)c->padded,(float4*)dst);
            vfplan::compare<<<520,256,0,s>>>(N*M,c->reference,dst,c->errors);
        }
        return true;
    }
    if(vfplan::multiply(s,N,K,M,x,w,buf,dst)){
        if(auto *r=vfplan::ctx->reference){
            gemm<64><<<dim3((M+63)/64,(N+63)/64),128,0,s>>>(N,K,M,x,w,r);
            vfplan::compare<<<(N*M+255)/256,256,0,s>>>(N*M,r,dst,vfplan::ctx->errors);
        }
        return true;
    }
#endif
    if(N<=32)gemm<32><<<dim3((M+63)/64,(N+31)/32),128,0,s>>>(N,K,M,x,w,dst);
    else gemm<64><<<dim3((M+63)/64,(N+63)/64),128,0,s>>>(N,K,M,x,w,dst);
    return true;
}
} // namespace tensor
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

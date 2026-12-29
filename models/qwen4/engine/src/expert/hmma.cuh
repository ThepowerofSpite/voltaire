#pragma once
// Included within vfexpert::detail. V100 native HMMA prefill, optional.
// A 32-lane warp owns two planes of 8 channels x P token rows. Each of the
// four independent Volta octets integrates a quarter of K before a two-step
// FP32 reduction. For gate/up, the planes fuse at the SwiGLU epilogue.
#if !defined(VFEXPERT_GROUP) || !defined(VFEXPERT_TAILS)
#error "VFEXPERT_HMMA needs VFEXPERT_GROUP and VFEXPERT_TAILS"
#endif
constexpr int hmma_p=VFEXPERT_HMMA;
static_assert(hmma_p==8 || hmma_p==16 || hmma_p==24 || hmma_p==32);
#ifdef VFEXPERT_HMMA_MIN
constexpr int hmma_min=VFEXPERT_HMMA_MIN;
#else
constexpr int hmma_min=128;
#endif
static_assert(hmma_min>0 && hmma_min<=max_tokens);
constexpr int hmma_jobs(int n) {
    // Up to 257 bins. At most 256 extra jobs due to rounding up.
    const int limit=(n*8+hmma_p-1)/hmma_p+256;
    return n*8<limit ? n*8 : limit;
}
constexpr size_t hmma_bytes_needed(int n,int tp=1) {
    return size_t(n)*8192/tp+sizeof(int)*(1+hmma_jobs(n)*hmma_p);
}
static __global__ void hmma_schedule(const int * ids,int slots,int * queue) {
    make_queue<hmma_p>(ids,slots,queue);
}
#ifdef VFEXPERT_HQ8
static __global__ void hmma_q8(const float * x,__half * dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float a=x[i];
    float m=fabsf(a);
#pragma unroll
    for(int step=16;step>0;step>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,step));
    const float scale=m/127.0f;
    const float code=m==0.f ? 0.f : roundf(a/scale);
    dst[i]=__float2half_rn(code*__half2float(__float2half_rn(scale)));
}
#endif
static __global__ void hmma_input(const float * x,__half * dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float4 a=reinterpret_cast<const float4 *>(x)[i];
    reinterpret_cast<__half2 *>(dst)[2*i]=__floats2half2_rn(a.x,a.y);
    reinterpret_cast<__half2 *>(dst)[2*i+1]=__floats2half2_rn(a.z,a.w);
}
static __device__ __forceinline__ void vol_mma(float (&c)[8],uint2 x,uint2 w) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
          "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
        : "r"(x.x),"r"(x.y),"r"(w.x),"r"(w.y));
}
static __device__ __forceinline__ uint2 half_four(U values,__half2 scale) {
    // 0x64xx in FP16 is 1024+xx. Flipping the input sign bit offsets
    // every signed byte by +128. The subtraction is therefore exact.
    const U v=values^0x80808080u;
    const U a=__byte_perm(v,0x64u,0x4140u),b=__byte_perm(v,0x64u,0x4342u);
    const __half2 off=__float2half2_rn(1152.0f);
    const __half2 x=__hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&a),off),scale);
    const __half2 y=__hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&b),off),scale);
    return make_uint2(*reinterpret_cast<const U *>(&x),*reinterpret_cast<const U *>(&y));
}
#include "hmma_direct.cuh"
static __device__ __forceinline__ float join4(float x) {
    x+=__shfl_xor_sync(0xffffffffu,x,4);
    return x+__shfl_xor_sync(0xffffffffu,x,8);
}
template<class T,int K,int P,int TP=1>
static __global__ __launch_bounds__(threads) void hmma_rows(
        const void * w,const void * gate,bool compact,const __half * x,const int * ids,
        const int * queue,void * dst) {
    constexpr bool fused=K==2048;
    static_assert((TP==1 || TP==2) && (K==2048 || K==512/TP));
    constexpr int M=fused ? 512/TP : 2048;
    constexpr int rows=fused ? 8 : 16;
    constexpr int parts=P/8;
    const int job=blockIdx.y;
    if(job>=queue[0]) return;
    const int * work=queue+1+job*P;
    const int expert=ids[work[0]];
    const int lane=threadIdx.x&31,quad=(lane>>2)&3;
    const int oct=(lane&3)+4*(lane>>4);
    const int row=(blockIdx.x*(threads/32)+(threadIdx.x/32))*rows;
    float c[2][parts][8]={};
    if (unsigned(expert)<256u) {
        const int base=expert*(4096/TP)+(row+oct)*(K/256);
        const uint4 * act[parts];
#pragma unroll
        for(int z=0;z<parts;++z) {
            const int slot=work[8*z+oct];
            const int input=slot<0 ? 0 : fused ? slot/8 : slot;
            act[z]=reinterpret_cast<const uint4 *>(x+input*K);
        }
#pragma unroll 1
        for(int g=quad;g<K/32;g+=4) {
            const int b=base+(g>>3);
            const HWords u=hmma_view<T,TP>(w,b,g&7,compact);
            const HWords v=hmma_view<T,TP>(fused ? gate : w,b+(fused ? 0 : 8*(K/256)),g&7,compact);
#pragma unroll
            for(int j=0;j<4;++j) {

                uint2 a,b1,d,e;
                hmma_eight<T>(u,j,a,b1);
                hmma_eight<T>(v,j,d,e);
#pragma unroll
                for(int z=0;z<parts;++z) {
                    const uint4 q=act[z][4*g+j];
                    const uint2 l=make_uint2(q.x,q.y),h=make_uint2(q.z,q.w);
                    vol_mma(c[0][z],l,a);
                    vol_mma(c[1][z],l,d);
                    vol_mma(c[0][z],h,b1);
                    vol_mma(c[1][z],h,e);
                }
            }
        }
    }
#pragma unroll
    for(int z=0;z<parts;++z) {
#pragma unroll
        for(int j=0;j<8;j+=2) {
            const float a=join4(c[0][z][j]),b=join4(c[0][z][j+1]);
            const float d=join4(c[1][z][j]),e=join4(c[1][z][j+1]);
            const int oy=8*z+(lane&1)+4*(lane>>4)+(j&2);
            const int ox=row+(lane&2)+(j&4);
            const int slot=work[oy];
            if(quad==0 && slot>=0) {
                if constexpr(fused) {
#ifdef VFEXPERT_HQ8
                    auto * h=static_cast<float *>(dst)+slot*M+ox;
                    *reinterpret_cast<float2 *>(h)=make_float2(silu_mul(d,a),silu_mul(e,b));
#else
                    auto * h=static_cast<__half *>(dst)+slot*M+ox;
                    *reinterpret_cast<__half2 *>(h)=__floats2half2_rn(silu_mul(d,a),silu_mul(e,b));
#endif
                } else {
                    auto * o=static_cast<float *>(dst)+slot*M+ox;
                    *reinterpret_cast<float2 *>(o)=make_float2(a,b);
                    *reinterpret_cast<float2 *>(o+8)=make_float2(d,e);
                }
            }
        }
    }
}
#ifdef VFEXPERT_HSPLIT
#include "hmma_split.cuh"
#endif
static inline bool hmma_type(int t) {
#ifdef VFEXPERT_TPDIRECT
    if(t==direct_iq3_s) return true;
#ifdef VFEXPERT_DIRECT3
    if(t==direct_iq3_xxs) return true;
#endif
#ifdef VFEXPERT_DIRECT2
    if(t==direct_iq2) return true;
#endif
#endif
    if(t>=2000) t-=2000;
    return t==16 || t==17 || t==18 || t==21 || t==22;
}
template<int K,int TP=1>
static inline void hmma_dispatch(cudaStream_t s,int n,int t,const void * w,const void * gate,
                                 const __half * x,const int * ids,const int * queue,void * out) {
    bool compact=t>=2000;
    if(compact)t-=2000;
#ifdef VFEXPERT_HSPLIT
    const dim3 grid((K==2048 ? 512/TP : 2048)/thin_rows<K>/(threads/32),hmma_jobs(n));
#define VFE_HMMA(N,T) case N: hmma_thin<T,K,hmma_p,TP><<<grid,threads,0,s>>>(w,gate,compact,x,ids,queue,out); break
#else
    const dim3 grid(K==2048 ? 512/TP/8/(threads/32) : 2048/16/(threads/32),hmma_jobs(n));
#define VFE_HMMA(N,T) case N: hmma_rows<T,K,hmma_p,TP><<<grid,threads,0,s>>>(w,gate,compact,x,ids,queue,out); break
#endif
#ifdef VFEXPERT_SOLO_REINDEX
    if(compact) {
        switch(t) {
            VFE_HMMA(16,Compact<block_iq2_xxs>);
            VFE_HMMA(17,Compact<block_iq2_xs>);
            VFE_HMMA(18,Compact<block_iq3_xxs>);
            VFE_HMMA(21,Compact<block_iq3_s>);
            VFE_HMMA(22,Compact<block_iq2_s>);
            default:invalid("HMMA compact weight");
        }
        return;
    }
#endif
    switch(t) {
        VFE_HMMA(16,block_iq2_xxs);
        VFE_HMMA(17,block_iq2_xs);
        VFE_HMMA(18,block_iq3_xxs);
        VFE_HMMA(21,block_iq3_s);
        VFE_HMMA(22,block_iq2_s);
#ifdef VFEXPERT_TPDIRECT
        VFE_HMMA(direct_iq3_s,Direct);
#ifdef VFEXPERT_DIRECT3
        VFE_HMMA(direct_iq3_xxs,IQ3XXSDirect);
#endif
#ifdef VFEXPERT_DIRECT2
        VFE_HMMA(direct_iq2,IQ2Direct);
#endif
#endif
        default: invalid("HMMA weight");
    }
#undef VFE_HMMA
}
template<int TP=1>
static inline void hmma_launch(cudaStream_t s,int n,const float * x,const int * ids,
                               const void * gate,const void * up,int tu,const void * down,int td,
                               float * out,void * scratch) {
    auto * act=reinterpret_cast<__half *>(out);
    auto * h=static_cast<__half *>(scratch);
    auto * queue=reinterpret_cast<int *>(h+n*8*(512/TP));
    hmma_schedule<<<1,256,0,s>>>(ids,n*8,queue);
#ifdef VFEXPERT_HQ8
    // Gate and up still read the half input prefix while writing FP32
    // fused rows beyond the prefix. Quantize before down reuses output.
    float * hidden=out+n*1024;
    hmma_q8<<<n*8,256,0,s>>>(x,act);
    hmma_dispatch<2048,TP>(s,n,tu,up,gate,act,ids,queue,hidden);
    hmma_q8<<<n*16/TP,256,0,s>>>(hidden,h);
#else
    hmma_input<<<n*2,256,0,s>>>(x,act);
    hmma_dispatch<2048,TP>(s,n,tu,up,gate,act,ids,queue,h);
#endif
    hmma_dispatch<512/TP,TP>(s,n,td,down,nullptr,h,ids,queue,out);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

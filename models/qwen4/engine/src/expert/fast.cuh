#pragma once
// Included inside vfexpert::detail. Eight word planes and one scale/sum
// plane per row let all lanes fetch consecutive 32-bit words from scratch.
// The exact sum is reused by every direct IQ3_S row and both projections.
#ifndef VFEXPERT_FAST_THREADS
constexpr int fast_threads=128;
#else
constexpr int fast_threads=VFEXPERT_FAST_THREADS;
#endif
static_assert(fast_threads==64 || fast_threads==128 || fast_threads==256);
template<int groups>
static __global__ void stripe(const float * __restrict__ x,U * __restrict__ p) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int lane=i&31;
    const int b=i>>5;
    const int offset=(b/groups)*groups*9+(b%groups);
    const float a=x[i];
    float m=fabsf(a);
#pragma unroll
    for (int step=16;step>0;step>>=1)
        m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,step));
    const float scale=m/127.0f;
    const int value=m==0.0f ? 0 : int(roundf(a/scale));
    U v=U(value)&255u;
    v|=__shfl_down_sync(0xffffffffu,v,1)<<8;
    v|=__shfl_down_sync(0xffffffffu,v,2)<<16;
    int sum=__dp4a(0x01010101,int(v),0);
#pragma unroll
    for (int step=4;step<=16;step<<=1) sum+=__shfl_xor_sync(0xffffffffu,sum,step);
    if (!(lane&3)) p[offset+(lane>>2)*groups]=v;
    if (!lane) {
        U h=__half_as_ushort(__float2half_rn(scale));
        p[offset+8*groups]=h|(U(sum)<<16);
    }
}
template<class T>
static __device__ __forceinline__ float fast_partial(const void * w,int b,int g,const Q8 & x,int sum) {
    if constexpr (std::is_same_v<T,Direct>) {
        const auto * q=static_cast<const Nibbles *>(w);
        const auto * a=reinterpret_cast<const Aux *>(static_cast<const uint8_t *>(w)+aux_offset);
        return direct_dot<true>(q[b*8+g],a[b],g,x,sum);
#ifdef VFEXPERT_DIRECT4
    } else if constexpr (std::is_same_v<T,Q4Direct<true>>) {
        return q4_direct_dot<true,true>(w,b,g,x,sum);
    } else if constexpr (std::is_same_v<T,Q4Direct<false>>) {
        return q4_direct_dot<false,true>(w,b,g,x,sum);
#endif
    } else return partial<T>(w,b,g,x);
}

template<class T,int K>
static __global__ __launch_bounds__(fast_threads) void fast_project(
        const void * __restrict__ weights,const void * __restrict__ gate,
        const U * __restrict__ x,const int * __restrict__ ids,float * __restrict__ out) {
    constexpr int groups=K/32;
    constexpr int width=K==512 ? 16 : 32;
    constexpr int M=K==512 ? 2048 : 512;
    const int slot=blockIdx.y, expert=ids[slot];
    const int lane=threadIdx.x%width;
    const int row=blockIdx.x*(fast_threads/width)+threadIdx.x/width;
    float u=0.f,a=0.f;
    if (unsigned(expert)<256u) {
        const int base=expert*4096+row*(K/256);
        const U * y=x+(K==512 ? slot : slot/8)*(9*groups);
#pragma unroll
        for (int i=lane;i<groups;i+=width) {
            const U meta=y[8*groups+i];
            Q8 q;
            q.d=fp16(uint16_t(meta));
#pragma unroll
            for (int j=0;j<8;++j) reinterpret_cast<U *>(q.qs)[j]=y[j*groups+i];
            const int sum=int(meta)>>16;
            u+=fast_partial<T>(weights,base+i/8,i&7,q,sum);
            if constexpr (K==2048) a+=fast_partial<T>(gate,base+i/8,i&7,q,sum);
        }
        u=reduce<width>(u);
        if constexpr (K==2048) a=reduce<width>(a);
    }
    if (lane==0) {
        if constexpr (K==2048) u=silu_mul(a,u);
        out[slot*M+row]=u;
    }
}
template<int K>
static inline void fast_dispatch(cudaStream_t s,int n,int t,const void * w,const void * gate,const U * x,
                                 const int * ids,float * out) {
    const dim3 grid(K==512 ? 2048*16/fast_threads : 512*32/fast_threads,8*n);
#define VFE_FAST(N,T) case N: fast_project<T,K><<<grid,fast_threads,0,s>>>(w,gate,x,ids,out); break
    switch (t) {
        VFE_FAST(12,block_q4_k);
#ifdef VFEXPERT_EXTRA_K
        VFE_FAST(13,block_q5_k);
        VFE_FAST(14,block_q6_k);
#endif
        VFE_FAST(16,block_iq2_xxs);
        VFE_FAST(17,block_iq2_xs);
        VFE_FAST(18,block_iq3_xxs);
        VFE_FAST(21,block_iq3_s);
        VFE_FAST(22,block_iq2_s);
        VFE_FAST(29,block_iq1_m);
        VFE_FAST(direct_iq3_s,Direct);
#ifdef VFEXPERT_DIRECT3
        VFE_FAST(direct_iq3_xxs,IQ3XXSDirect);
#endif
#ifdef VFEXPERT_DIRECT4
        VFE_FAST(direct_q4_k,Q4Direct<true>);
        VFE_FAST(compact_q4_k,Q4Direct<false>);
#endif
#ifdef VFEXPERT_COMPACT
        VFE_FAST(2016,Compact<block_iq2_xxs>);
        VFE_FAST(2017,Compact<block_iq2_xs>);
        VFE_FAST(2018,Compact<block_iq3_xxs>);
        VFE_FAST(2021,Compact<block_iq3_s>);
        VFE_FAST(2022,Compact<block_iq2_s>);
#endif
#ifdef VFEXPERT_DIRECT2
        VFE_FAST(direct_iq2,IQ2Direct);
#endif
        default: invalid("fast projection type");
    }
#undef VFE_FAST
}
static inline void fast_launch(cudaStream_t s,int n,const float * x,const int * ids,
                               const void * gate,const void * up,int t,const void * down,int td,
                               float * out,void * scratch) {
    auto * p=static_cast<U *>(scratch);
    stripe<64><<<n*2048/256,256,0,s>>>(x,p);
    fast_dispatch<2048>(s,n,t,up,gate,p,ids,out);
    stripe<16><<<n*8*512/256,256,0,s>>>(out,p);
    fast_dispatch<512>(s,n,td,down,nullptr,p,ids,out);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

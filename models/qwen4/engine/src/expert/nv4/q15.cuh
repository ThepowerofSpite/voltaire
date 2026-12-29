#pragma once
// Included inside vfexpert::nv4::detail. Two balanced base-256 planes
// turn signed 15-bit activation precision into two ordinary signed DP4As.
// For one group the worst numerator is 16*12*32512 = 6242304, exactly
// representable in both int32 and binary32.
template<bool bias>
static __global__ void to_q15(const float * x,int4 * packed,int groups) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,lane=i&15,g=i/16;
    const float a=x[i];
    float m=fabsf(a);
#pragma unroll
    for(int k=8;k>0;k>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,k,16));
    const float d=m*(1.f/32512.f);
    const int v=d==0.f ? 0 : __float2int_rn(a/d);
    const int hi=(v+128)>>8,lo=v-hi*256;
    U pair=(U(hi)&255u)|((U(lo)&255u)<<8);
    pair|=__shfl_down_sync(0xffffffffu,pair,1,16)<<16;
    const U t=__shfl_down_sync(0xffffffffu,pair,2,16);
    if(!(lane&3)) {
        reinterpret_cast<U *>(packed)[4*g+lane/4]=__byte_perm(pair,t,0x6420);
        reinterpret_cast<U *>(packed+groups)[4*g+lane/4]=__byte_perm(pair,t,0x7531);
    }
    if(!lane)reinterpret_cast<float *>(packed+2*groups)[g]=d;
    if constexpr(bias) {
        // Shift the E2M1 table by 12 to remove its sign conversion. Pay for
        // one correction per activation block, shared across all rows.
        int sum=v;
#pragma unroll
        for(int k=8;k>0;k>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,k,16);
        if(!lane)reinterpret_cast<int *>(packed)[groups*9+g]=-12*sum;
    }
}
static __device__ __forceinline__ int four_dp(int4 q,int4 v) {
    int a=__dp4a(q.x,v.x,0),b=__dp4a(q.z,v.z,0);
    a=__dp4a(q.y,v.y,a);b=__dp4a(q.w,v.w,b);
    return a+b;
}
struct Q15Coefficients {int4 q; float scale;};
struct Q15Activation {int4 hi,lo; float d; int correction;};
template<bool bias>
static __device__ __forceinline__ Q15Coefficients read16(Matrix w,int i) {
    const uint2 v=reinterpret_cast<const uint2 *>(w.weight)[i];
    if constexpr(bias) {
        return {make_int4(int(biased_bytes(v.x)),int(biased_bytes(v.x>>16)),
                          int(biased_bytes(v.y)),int(biased_bytes(v.y>>16))),e4_direct(w.weight_scale[i])};
    } else {
        return {make_int4(int(int_bytes(v.x)),int(int_bytes(v.x>>16)),
                          int(int_bytes(v.y)),int(int_bytes(v.y>>16))),e4(w.weight_scale[i])};
    }
}
template<bool bias>
static __device__ __forceinline__ Q15Activation read_q15(const int4 * x,int groups,int j) {
    int correction=0;
    if constexpr(bias)correction=reinterpret_cast<const int *>(x)[groups*9+j];
    return {x[j],x[j+groups],reinterpret_cast<const float *>(x+2*groups)[j],correction};
}
static __device__ __forceinline__ float pair_dot(Q15Coefficients w,Q15Activation v) {
    const int num=four_dp(w.q,v.hi)*256+four_dp(w.q,v.lo)+v.correction;
    return (v.d*w.scale)*(num*0.5f);
}
template<int K,bool bias>
static __global__ __launch_bounds__(threads) void q15_rows(
        Matrix up,Matrix gate,const int4 * x,int groups,const int * ids,float * out) {
    constexpr bool fused=K==2048;
    constexpr int width=fused ? 32 : 16, M=fused ? 256 : 2048;
    const int slot=blockIdx.y,e=ids[slot],lane=threadIdx.x%width;
    const int row=blockIdx.x*(threads/width)+threadIdx.x/width;
    float u=0.f,a=0.f;
    if(unsigned(e)<256u) {
        const int base=e*32768+row*(K/16);
        const int start=(fused ? slot/8 : slot)*(K/16);
#pragma unroll
        for(int k=lane;k<K/16;k+=width) {
            const auto v=read_q15<bias>(x,groups,start+k);
            u+=pair_dot(read16<bias>(up,base+k),v);
            if constexpr(fused)a+=pair_dot(read16<bias>(gate,base+k),v);
        }
        u=reduce<width>(u)*up.weight_scale_2[e];
        if constexpr(fused)a=reduce<width>(a)*gate.weight_scale_2[e];
    }
    if(lane==0) {
        if constexpr(fused)u=swiglu(a,u);
        out[slot*M+row]=u;
    }
}
template<bool bias=false>
static inline void q15_launch(cudaStream_t s,int n,const float * x,const int * ids,
                             Matrix gate,Matrix up,Matrix down,float * out,void * scratch) {
    auto * q=static_cast<int4 *>(scratch);
    const int groups=n*128;
    to_q15<bias><<<n*8,256,0,s>>>(x,q,groups);
    q15_rows<2048,bias><<<dim3(64,n*8),threads,0,s>>>(up,gate,q,groups,ids,out);
    to_q15<bias><<<n*8,256,0,s>>>(out,q,groups);
    q15_rows<256,bias><<<dim3(256,n*8),threads,0,s>>>(down,Matrix{},q,groups,ids,out);
}

// Multiple slots that share an expert also share its per-16 integer code
// expansion. K traversal and reduction order must match q15_rows.
#ifdef VFNV4_Q15_P
constexpr int q15_p=VFNV4_Q15_P;
#else
constexpr int q15_p=2;
#endif
static_assert(q15_p==2 || q15_p==4);
template<int K,int P,bool bias>
static __device__ __forceinline__ void q15_task(Matrix up,Matrix gate,const int4 * x,int groups,
                                             const int * ids,const int * work,float * out) {
    constexpr bool fused=K==2048;
    constexpr int width=fused ? 32 : 16, M=fused ? 256 : 2048;
    const int lane=threadIdx.x%width,e=ids[work[0]];
    const int row=blockIdx.x*(threads/width)+threadIdx.x/width;
    float u[P]={},a[P]={};
    if(unsigned(e)<256u) {
        const int base=e*32768+row*(K/16);
        int start[P];
#pragma unroll
        for(int p=0;p<P;++p) {
            const int slot=work[p]<0 ? 0 : work[p];
            start[p]=(fused ? slot/8 : slot)*(K/16)+lane;
        }
#pragma unroll 1
        for(int k=0;k<K/16;k+=width) {
            const auto wu=read16<bias>(up,base+lane+k);
            Q15Coefficients wa;
            if constexpr(fused)wa=read16<bias>(gate,base+lane+k);
#pragma unroll
            for(int p=0;p<P;++p) {
                const auto v=read_q15<bias>(x,groups,start[p]+k);
                u[p]+=pair_dot(wu,v);
                if constexpr(fused)a[p]+=pair_dot(wa,v);
            }
        }
#pragma unroll
        for(int p=0;p<P;++p) {
            u[p]=reduce<width>(u[p])*up.weight_scale_2[e];
            if constexpr(fused)a[p]=reduce<width>(a[p])*gate.weight_scale_2[e];
        }
    }
#pragma unroll
    for(int p=0;p<P;++p) {
        if(lane==0 && work[p]>=0) {
            if constexpr(fused)u[p]=swiglu(a[p],u[p]);
            out[work[p]*M+row]=u[p];
        }
    }
}
template<int K,bool bias>
static __global__ __launch_bounds__(threads) void q15_group_rows(
        Matrix up,Matrix gate,const int4 * x,int groups,const int * ids,const int * queue,float * out) {
    if(blockIdx.y>=unsigned(queue[0]))return;
    const int * work=queue+1+q15_p*blockIdx.y;
    if(work[1]<0)q15_task<K,1,bias>(up,gate,x,groups,ids,work,out);
    else if constexpr(q15_p==4) {
        if(work[2]<0)q15_task<K,2,bias>(up,gate,x,groups,ids,work,out);
        else q15_task<K,4,bias>(up,gate,x,groups,ids,work,out);
    } else q15_task<K,2,bias>(up,gate,x,groups,ids,work,out);
}
template<bool bias=false>
static inline void q15_group_launch(cudaStream_t s,int n,const float * x,const int * ids,
                             Matrix gate,Matrix up,Matrix down,float * out,void * scratch) {
    auto * q=static_cast<int4 *>(scratch);
    const int groups=n*128,jobs=job_limit(n,q15_p);
    auto * queue=reinterpret_cast<int *>(q)+groups*(bias ? 10 : 9);
    schedule<q15_p><<<1,256,0,s>>>(ids,n,queue);
    to_q15<bias><<<n*8,256,0,s>>>(x,q,groups);
    q15_group_rows<2048,bias><<<dim3(64,jobs),threads,0,s>>>(up,gate,q,groups,ids,queue,out);
    to_q15<bias><<<n*8,256,0,s>>>(out,q,groups);
    q15_group_rows<256,bias><<<dim3(256,jobs),threads,0,s>>>(down,Matrix{},q,groups,ids,queue,out);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// Independent CUDA C++17, sm_70. One tensor-parallel rank.
// Device-resident weights, caller-provided work space, no synchronization.
#include "format.cuh"
#ifdef VFEXPERT_WARP_QUEUE
#include "../matched.cuh"
#endif
#include <cstdlib>
#include <cstdio>
namespace vfexpert { namespace nv4 {
namespace detail {
constexpr int threads=128,max_tokens=512;
#ifdef VFNV4_LARGE_P
constexpr int large_p=VFNV4_LARGE_P;
#else
constexpr int large_p=16;
#endif
static_assert(large_p==8 || large_p==16 || large_p==24 || large_p==32);
constexpr int job_limit(int n,int p) {
    const int bound=(8*n+p-1)/p+256;
    return 8*n<bound ? 8*n : bound;
}
static inline void fail(const char * reason) {
    std::fprintf(stderr,"vfexpert::nv4 invalid %s\n",reason);
    std::abort();
}
template<int P>
static __global__ void schedule(const int * ids,int n,int * queue) {
#ifdef VFEXPERT_WARP_QUEUE
    ::vfexpert::routing::build<P,true>(ids,n*8,queue);
#else
    __shared__ int freq[257],start[257],keys[4096],jobs;
    const int t=threadIdx.x;
    if(t==0)jobs=0;
    for(int i=t;i<257;i+=256)freq[i]=0;
    __syncthreads();
    for(int i=t;i<n*8;i+=256) {
        int e=ids[i];
        if(unsigned(e)>=256u)e=256;
        keys[i]=(e<<16)|atomicAdd(&freq[e],1);
    }
    __syncthreads();
    for(int i=t;i<257;i+=256)
        if(freq[i])start[i]=atomicAdd(&jobs,(freq[i]+P-1)/P);
    __syncthreads();
    if(!t)queue[0]=jobs;
    for(int i=t;i<n*8;i+=256) {
        int e=keys[i]>>16,rank=keys[i]&65535;
        int * task=queue+1+P*start[e];
        task[rank]=i;
        if(rank+1==freq[e])
            for(int j=rank+1;j%P;++j)task[j]=-1;
    }
#endif
}
static __device__ __forceinline__ float swiglu(float gate,float up) {
    return up*(gate/(1.f+expf(-gate)));
}
static __device__ __forceinline__ float bf(uint16_t u) {
    return __uint_as_float(U(u)<<16);
}
static __device__ __forceinline__ U h2_bits(__half2 v) {
    return *reinterpret_cast<const U *>(&v);
}
static __device__ __forceinline__ __half2 as_h2(U v) {
    return *reinterpret_cast<const __half2 *>(&v);
}
static __device__ __forceinline__ uint2 half_four(U c,__half2 s) {
    const U bytes=high_bytes(c);
    const U lo=__byte_perm(bytes,0,0x1404u);
    const U hi=__byte_perm(bytes,0,0x3424u);
    return make_uint2(h2_bits(__hmul2(as_h2(lo),s)),h2_bits(__hmul2(as_h2(hi),s)));
}
static __device__ __forceinline__ U bf_pair(U v) {
    return h2_bits(__floats2half2_rn(__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u)));
}
static __device__ __forceinline__ void mma(float (&c)[8],uint2 a,uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
          "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
        : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
}
static __device__ __forceinline__ float sum4(float x) {
    x+=__shfl_xor_sync(0xffffffffu,x,4);
    return x+__shfl_xor_sync(0xffffffffu,x,8);
}
// Two adjacent HMMA result registers in the same lane represent rows
// separated by two in the octet. Place the coarse activation in the first
// and its scaled roundoff in the second, sharing each weight register.
template<int K,bool twofold>
static __device__ __forceinline__ void write_pair(__half * dst,float a,float b) {
    const __half2 v=__floats2half2_rn(a,b);
    *reinterpret_cast<__half2 *>(dst)=v;
    if constexpr(twofold) {
        const float2 h=__half22float2(v);
        *reinterpret_cast<__half2 *>(dst+K)=__floats2half2_rn((a-h.x)*1024.f,(b-h.y)*1024.f);
    }
}
template<bool twofold>
static __global__ void cast_input(const float * src,__half * out) {
    const int i=blockIdx.x*256+threadIdx.x;
    const float4 v=reinterpret_cast<const float4 *>(src)[i];
    auto * dst=out+i*4+(twofold ? (i/512)*2048 : 0);
    write_pair<2048,twofold>(dst,v.x,v.y);
    write_pair<2048,twofold>(dst+2,v.z,v.w);
}
template<bool twofold>
static __device__ __forceinline__ float joined(const float * c,int j) {
    if constexpr(twofold)return sum4(fmaf(c[j+2],1.f/1024.f,c[j]));
    else return sum4(c[j]);
}
struct Packed {uint4 code;uint16_t scales;};
template<bool bf16>
static __device__ __forceinline__ Packed read32(Matrix m,int group) {
    if constexpr (bf16)return {};
    else return {reinterpret_cast<const uint4 *>(m.weight)[group],
                 reinterpret_cast<const uint16_t *>(m.weight_scale)[group]};
}
// The low eight positive E4M3 scales are exact half high bytes. This
// alternative keeps exceptional/signed inputs on the reference decoder.
static __device__ __forceinline__ uint16_t e4_lut(unsigned raw) {
    if(raw>=127u)return e4_half(raw);
    const unsigned small=__byte_perm(0x1e1c1800u,0x23222120u,raw&7u);
    return uint16_t(raw<8u ? small<<8 : 0x2000u+(raw<<7));
}
template<bool bf16,bool fastscale=false>
static __device__ __forceinline__ void unpack(Matrix m,Packed w,int group,int j,uint2 & a,uint2 & b) {
    if constexpr (bf16) {
        uint4 vals=reinterpret_cast<const uint4 *>(m.weight)[4*group+j];
        a=make_uint2(bf_pair(vals.x),bf_pair(vals.y));
        b=make_uint2(bf_pair(vals.z),bf_pair(vals.w));
    } else {
        U c=j==0 ? w.code.x : j==1 ? w.code.y : j==2 ? w.code.z : w.code.w;
        const unsigned scale=(w.scales>>(8*(j/2)))&255u;
        const uint16_t sd=fastscale ? e4_lut(scale) : e4_half(scale);
        const auto s=__half2half2(__ushort_as_half(sd));
        a=half_four(c,s);
        b=half_four(c>>16,s);
    }
}
template<bool bf16,int K,int P,bool twofold,bool fastscale=false,bool pred=false,int cta=threads>
static __device__ __forceinline__ void tensor_tile(
        Matrix up,Matrix gate,const __half * x,const int * ids,const int * work,int tile,void * out) {
    constexpr bool fused=K==2048;
    constexpr int M=fused ? 256 : 2048;
    constexpr int parts=twofold ? P/4 : P/8,rows=fused ? 8 : 16;
    static_assert(parts>=1 && P==parts*(twofold ? 4 : 8));
    const int e=ids[work[0]];
    const int lane=threadIdx.x&31,quad=(lane>>2)&3,oct=(lane&3)+4*(lane>>4);
    const int row=(tile*(cta/32)+threadIdx.x/32)*rows;
    float c[2][parts][8]={};
    float su=1.f,sg=1.f;
    if(unsigned(e)<256u) {
        if constexpr (!bf16) {
            su=up.weight_scale_2[e];
            sg=fused ? gate.weight_scale_2[e] : su;
        }
        const int base=e*16384+(row+oct)*(K/32);
        const uint4 * act[parts];bool valid[parts];
#pragma unroll
        for(int z=0;z<parts;++z) {
            const int j=twofold ? 4*z+(oct&1)+2*(oct>>2) : 8*z+oct;
            const int slot=work[j];
            valid[z]=slot>=0;
            int index=slot<0 ? 0 : fused ? slot/8 : slot;
            if constexpr(twofold)index=index*2+((oct>>1)&1);
            act[z]=reinterpret_cast<const uint4 *>(x+index*K);
        }
        const Matrix other=fused ? gate : up;
#pragma unroll 1
        for(int g=quad;g<K/32;g+=4) {
            const int i=base+g,l=i+(fused ? 0 : 8*(K/32));
            const Packed u=read32<bf16>(up,i),v=read32<bf16>(other,l);
#pragma unroll
            for(int j=0;j<4;++j) {
                uint2 a,b,d,f;
                unpack<bf16,fastscale>(up,u,i,j,a,b);
                unpack<bf16,fastscale>(other,v,l,j,d,f);
#pragma unroll
                for(int z=0;z<parts;++z) {
                    uint4 q;
                    if constexpr(pred)q=valid[z] ? __ldg(act[z]+4*g+j) : make_uint4(0,0,0,0);
                    else q=act[z][4*g+j];
                    const uint2 lo=make_uint2(q.x,q.y),hi=make_uint2(q.z,q.w);
                    mma(c[0][z],lo,a);mma(c[1][z],lo,d);
                    mma(c[0][z],hi,b);mma(c[1][z],hi,f);
                }
            }
        }
    }
#pragma unroll
    for(int z=0;z<parts;++z) {
#pragma unroll
        for(int j=0;j<8;j+=(twofold ? 4 : 2)) {
            const float a=joined<twofold>(c[0][z],j)*su,b=joined<twofold>(c[0][z],j+1)*su;
            const float d=joined<twofold>(c[1][z],j)*sg,f=joined<twofold>(c[1][z],j+1)*sg;
            const int y=twofold ? 4*z+(lane&1)+2*(lane>>4) : 8*z+(lane&1)+4*(lane>>4)+(j&2);
            const int slot=work[y];
            int ox=row+(lane&2)+(j&4);
            if(quad==0 && slot>=0) {
                if constexpr (fused) {
                    auto * h=static_cast<__half *>(out)+slot*M*(twofold ? 2 : 1)+ox;
                    write_pair<M,twofold>(h,swiglu(d,a),swiglu(f,b));
                } else {
                    auto * dst=static_cast<float *>(out)+slot*M+ox;
                    *reinterpret_cast<float2 *>(dst)=make_float2(a,b);
                    *reinterpret_cast<float2 *>(dst+8)=make_float2(d,f);
                }
            }
        }
    }
}
template<bool bf16,int K,int P,bool twofold=false>
static __global__ __launch_bounds__(threads) void tensor_rows(
        Matrix up,Matrix gate,const __half * x,const int * ids,const int * queue,void * out) {
    if(blockIdx.y>=unsigned(queue[0]))return;
    tensor_tile<bf16,K,P,twofold>(up,gate,x,ids,queue+1+P*blockIdx.y,blockIdx.x,out);
}
template<bool bf16,int P,bool twofold=false>
static inline void tensor(cudaStream_t s,int n,const float * x,const int * ids,
                          Matrix gate,Matrix up,Matrix down,float * out,void * scratch) {
    auto * act=reinterpret_cast<__half *>(out);
    auto * h=static_cast<__half *>(scratch);
    auto * queue=reinterpret_cast<int *>(h+n*8*256*(twofold ? 2 : 1));
    const int jobs=job_limit(n,P);
    schedule<P><<<1,256,0,s>>>(ids,n,queue);
    cast_input<twofold><<<n*2,256,0,s>>>(x,act);
    tensor_rows<bf16,2048,P,twofold><<<dim3(8,jobs),threads,0,s>>>(up,gate,act,ids,queue,h);
    tensor_rows<bf16,256,P,twofold><<<dim3(32,jobs),threads,0,s>>>(down,Matrix{},h,ids,queue,out);
}
template<int width>
static __device__ __forceinline__ float reduce(float v) {
#pragma unroll
    for(int r=width/2;r>0;r>>=1)v+=__shfl_xor_sync(0xffffffffu,v,r,width);
    return v;
}
struct Q8 {float d; int v[8];};
static __global__ void quantize(const float * x,Q8 * dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=x[i],m=fabsf(a);
#pragma unroll
    for(int s=16;s>0;s>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,s));
    const float d=m/127.f;
    auto & q=dst[i/32];
    reinterpret_cast<int8_t *>(q.v)[i&31]=m==0.f ? 0 : int8_t(roundf(a/d));
    if(!(i&31))q.d=d;
}
template<bool bf16,bool q8>
static __device__ __forceinline__ float scalar_group(Matrix w,int group,const void * x,int g) {
    if constexpr (q8) {
        const auto & y=static_cast<const Q8 *>(x)[g/2];
        auto u=reinterpret_cast<const uint2 *>(w.weight)[group];
        const int * p=y.v+(g&1)*4;
        int v=__dp4a(int(int_bytes(u.x)),p[0],0);
        v=__dp4a(int(int_bytes(u.x>>16)),p[1],v);
        v=__dp4a(int(int_bytes(u.y)),p[2],v);
        v=__dp4a(int(int_bytes(u.y>>16)),p[3],v);
        return (e4(w.weight_scale[group])*y.d)*(v*0.5f);
    } else {
        const float * y=static_cast<const float *>(x)+16*g;
        float s=0.f;
        if constexpr (bf16) {
            const auto * p=reinterpret_cast<const uint16_t *>(w.weight)+16*group;
#pragma unroll
            for(int j=0;j<16;++j)s=fmaf(bf(p[j]),y[j],s);
        } else {
            const auto * p=w.weight+8*group;
            float d=e4(w.weight_scale[group]);
#pragma unroll
            for(int j=0;j<16;++j)
                s=fmaf(d*e2((p[j/2]>>(4*(j&1)))&15u),y[j],s);
        }
        return s;
    }
}
template<bool bf16,bool q8,int K>
static __global__ __launch_bounds__(threads) void ordinary_rows(
        Matrix up,Matrix gate,const void * x,const int * ids,float * out) {
    constexpr bool fused=K==2048;
    constexpr int M=fused ? 256 : 2048,width=fused ? 32 : 16;
    const int lane=threadIdx.x%width,row=blockIdx.x*(threads/width)+threadIdx.x/width;
    const int slot=blockIdx.y,e=ids[slot];
    float u=0.f,a=0.f;
    if(unsigned(e)<256u) {
        const int base=e*32768+row*(K/16),r=fused ? slot/8 : slot;
        const void * y;
        if constexpr(q8)y=static_cast<const Q8 *>(x)+r*(K/32);
        else y=static_cast<const float *>(x)+r*K;
#pragma unroll 1
        for(int g=lane;g<K/16;g+=width) {
            u+=scalar_group<bf16,q8>(up,base+g,y,g);
            if constexpr(fused)a+=scalar_group<bf16,q8>(gate,base+g,y,g);
        }
        u=reduce<width>(u);
        if constexpr(fused)a=reduce<width>(a);
        if constexpr(!bf16) {
            u*=up.weight_scale_2[e];
            if constexpr(fused)a*=gate.weight_scale_2[e];
        }
    }
    if(lane==0) {
        if constexpr(fused)u=swiglu(a,u);
        out[slot*M+row]=u;
    }
}
template<bool bf16,bool q8>
static inline void ordinary(cudaStream_t s,int n,const float * x,const int * ids,
                            Matrix gate,Matrix up,Matrix down,float * out,void * scratch) {
    const void * src=x;
    float * h=static_cast<float *>(scratch);
    const void * hidden=h;
    if constexpr(q8) {
        auto * q=static_cast<Q8 *>(scratch);
        quantize<<<n*8,256,0,s>>>(x,q);
        src=hidden=q;
        h=out;
    }
    ordinary_rows<bf16,q8,2048><<<dim3(64,n*8),threads,0,s>>>(up,gate,src,ids,h);
    if constexpr(q8)quantize<<<n*8,256,0,s>>>(h,static_cast<Q8 *>(scratch));
    ordinary_rows<bf16,q8,256><<<dim3(256,n*8),threads,0,s>>>(down,Matrix{},hidden,ids,out);
}
#include "q15.cuh"
template<bool bf16>
static inline void run(cudaStream_t s,int n,const float * x,const int * ids,
                       Matrix gate,Matrix up,Matrix down,float * out,void * scratch,Mode mode) {
    if(!n)return;
    if(n<0 || n>max_tokens || !x || !ids || !out || !scratch ||
       ((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u))
        fail("shape or buffer alignment");
    auto valid=[](Matrix w) {
        return w.weight && !(uintptr_t(w.weight)&15u) &&
            (bf16 || (w.weight_scale && !(uintptr_t(w.weight_scale)&1u) && w.weight_scale_2));
    };
    if(!valid(gate) || !valid(up) || !valid(down))fail("weight alignment");
    if(mode==Mode::exact32) {
        ordinary<bf16,false>(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::q8) {
        if constexpr(bf16)fail("BF16 Q8 mode");
        else ordinary<false,true>(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::q15) {
        if constexpr(bf16)fail("BF16 Q15 mode");
        else q15_launch(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::q15_group) {
        if constexpr(bf16)fail("BF16 Q15 group mode");
        else q15_group_launch(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::q15_bias || mode==Mode::q15_bias_group) {
        if constexpr(bf16)fail("BF16 Q15 bias mode");
        else if(mode==Mode::q15_bias)q15_launch<true>(s,n,x,ids,gate,up,down,out,scratch);
        else q15_group_launch<true>(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::twofold) {
        tensor<bf16,4,true>(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::twofold_wide) {
        tensor<bf16,8,true>(s,n,x,ids,gate,up,down,out,scratch);
    } else if(mode==Mode::tensor) {
        if(n<128) tensor<bf16,8>(s,n,x,ids,gate,up,down,out,scratch);
        else tensor<bf16,large_p>(s,n,x,ids,gate,up,down,out,scratch);
    } else fail("mode");
}
} // namespace detail
inline size_t scratch_bytes(int maxN) {
    if(maxN<=0)return 0;
    const size_t f32=size_t(maxN)*8192;
    const size_t half=size_t(maxN)*4096+4*(1+detail::job_limit(maxN,detail::large_p)*detail::large_p);
    const size_t paired=f32+4*(1+detail::job_limit(maxN,8)*8);
    return paired>half ? paired : half;
}
inline void launch(cudaStream_t s,int n,const float * x,const int * ids,Matrix gate,Matrix up,Matrix down,
                   float * out,void * scratch,Mode mode=Mode::tensor) {
    detail::run<false>(s,n,x,ids,gate,up,down,out,scratch,mode);
}
inline void launch_bf16(cudaStream_t s,int n,const float * x,const int * ids,
                        const uint16_t * gate,const uint16_t * up,const uint16_t * down,
                        float * out,void * scratch,Mode mode=Mode::tensor) {
    auto w=[](const uint16_t * v) {return Matrix{reinterpret_cast<const uint8_t *>(v),nullptr,nullptr};};
    detail::run<true>(s,n,x,ids,w(gate),w(up),w(down),out,scratch,mode);
}
} } // namespace vfexpert::nv4
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

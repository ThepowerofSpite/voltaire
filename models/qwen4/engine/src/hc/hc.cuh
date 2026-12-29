#pragma once
// Include after vf::mm. Plain GGUF weight payloads, folded F32 norm gains.
// N=B*T rows, ordered b*T+t. All activation and state arrays are F32.
// CUDA allocations, error queries and synchronization stay outside graph capture.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <stdexcept>
#include "host.hpp"
#ifdef VF_PROMPT_LAB
#include "../dense/plan.cuh"
#endif

namespace vfhc {
struct HC {
    const float* norm;
    const void* down;
    const void* up;
    int down_type,up_type;
};
struct PLE {
    const float *norm_key,*norm_query,*norm_conv;
    const void *key,*value,*conv;
    int key_type,value_type,conv_type;
};
struct EH {
    const float *enorm,*hnorm;
    const void* proj;
    int type;
};
constexpr std::size_t scratch_floats(int N){return std::size_t(16928)*N;}
// Preserve the oldest tap at t-9 across every rejected guess after t.
#ifdef VF_LOOKAHEAD8
constexpr int ring=16;
#else
constexpr int ring=12;
#endif
constexpr std::size_t history_floats(int B){return std::size_t(ring)*8192*B;}
constexpr std::size_t input_bytes(int N){return std::size_t(2048)*N*sizeof(float);}
inline cudaError_t pin(float** p,int N){return cudaMallocHost(reinterpret_cast<void**>(p),input_bytes(N));}
inline cudaError_t upload(cudaStream_t s,int N,const float* pinned,float* device){
    return cudaMemcpyAsync(device,pinned,input_bytes(N),cudaMemcpyHostToDevice,s);
}

namespace detail {
static __device__ __forceinline__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
static __device__ __forceinline__ float silu(float x){return x/(1.f+expf(-x));}
static __device__ __forceinline__ float warp_sum(float a){
    #pragma unroll
    for(int d=16;d;d>>=1)a+=__shfl_xor_sync(0xffffffffu,a,d);
    return a;
}
template<int THREADS>
static __device__ __forceinline__ float reduce(float a,float* shared){
    a=warp_sum(a);
    int lane=threadIdx.x&31;
    if(!lane)shared[threadIdx.x>>5]=a;
    __syncthreads();
    return warp_sum(lane<THREADS/32?shared[lane]:0.f);
}
static __device__ __forceinline__ float sq(float4 x){
    return x.x*x.x+x.y*x.y+x.z*x.z+x.w*x.w;
}
static __device__ __forceinline__ float4 mul(float4 x,float scale){
    return make_float4(x.x*scale,x.y*scale,x.z*scale,x.w*scale);
}
static __device__ __forceinline__ float4 apply(float4 x,float4 g,float scale){
    return make_float4((x.x*scale)*g.x,(x.y*scale)*g.y,(x.z*scale)*g.z,(x.w*scale)*g.w);
}
static __device__ __forceinline__ float4 read4(const float* p,int i){
    return reinterpret_cast<const float4*>(p)[i];
}
static __device__ __forceinline__ void write4(float* p,int i,float4 x){
    reinterpret_cast<float4*>(p)[i]=x;
}
static __global__ void broadcast(const float* w,float* r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    write4(r,i,read4(w,(i/2048)*512+(i&511)));
}
static __global__ void norm(const float* x,const float* gain,float* z){
    __shared__ float sum[16];
    int i=blockIdx.x*512+threadIdx.x;
    float4 v=read4(x,i);
    float scale=rsqrtf(reduce<512>(sq(v),sum)*(1.f/2048)+1.e-6f);
    write4(z,i,apply(v,read4(gain,i&2047),scale));
}
template<bool WithInject,int Pitch=260>
static __global__ void lower(const float* lo,float* h,float* coeff){
    int n=blockIdx.x,t=threadIdx.x;
    const float* row=lo+n*(WithInject?Pitch:256);
    h[n*256+t]=silu(.25f*row[t]);
    if constexpr(WithInject)if(t<4)coeff[4*n+t]=2.f*sigmoid(.25f*row[256+t]);
}
static __global__ void collapse(const float* z,const float* gates,float* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int k=(j/2048)*8192+(j&2047);
    float v=0.f;
    #pragma unroll
    for(int r=0;r<4;++r){
        const int i=k+r*2048;
        v=fmaf(z[i],sigmoid(gates[i]),v);
    }
    out[j]=.25f*v;
}
static __global__ void scatter(float* x,const float* y,const float* coeff){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]=fmaf(y[(i/8192)*2048+(i&2047)],coeff[i/2048],x[i]);
}

// The MTP hidden norm spans the entire previous 8192-vector.
// The word uses its own 2048-vector norm and is shared by the four streams.
static __global__ void ehnorm(const float* old,const float* gain,float* cat){
    __shared__ float sum[32];
    int n=blockIdx.x,t=threadIdx.x;
    int i=n*2048+t;
    float4 x=read4(old,i),y=read4(old,i+1024);
    float s=rsqrtf(reduce<1024>(sq(x)+sq(y),sum)*(1.f/8192)+1.e-6f);
    int j=n*4096+(t>>9)*1024+(t&511)+512;
    write4(cat,j,apply(x,read4(gain,t),s));
    write4(cat,j+2048,apply(y,read4(gain,t+1024),s));
}
static __global__ void eword(const float* word,const float* gain,float* cat){
    __shared__ float sum[16];
    int n=blockIdx.x,t=threadIdx.x;
    float4 v=read4(word,n*512+t);
    float s=rsqrtf(reduce<512>(sq(v),sum)*(1.f/2048)+1.e-6f);
    v=apply(v,read4(gain,t),s);
    #pragma unroll
    for(int r=0;r<4;++r)write4(cat,n*4096+r*1024+t,v);
}

// key is overwritten with the normalized conv input. Each block owns one
// complete HC stream, so its old values are no longer needed after the dot.
static __global__ void pregate(float* key,const float* value,const float* residual,PLE w,float* gate){
    __shared__ float sums[4][16];
    __shared__ float4 product[512];
    const int t=threadIdx.x,row=blockIdx.x,n=row/4,i=row*512+t,k=i&2047;
    float4 a=read4(key,i),b=read4(residual,i);
    float sk=rsqrtf(reduce<512>(sq(a),sums[0])*(1.f/2048)+1.e-6f);
    float sqr=rsqrtf(reduce<512>(sq(b),sums[1])*(1.f/2048)+1.e-6f);
    a=apply(a,read4(w.norm_key,k),sk);
    b=apply(b,read4(w.norm_query,k),sqr);
    product[t]=make_float4(a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w);
    __syncthreads();
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<4;++j)sum+=reinterpret_cast<float*>(product)[t+512*j];
    float s=reduce<512>(sum,sums[2])*(1.f/sqrtf(2048.f));
    float v=sqrtf(fmaxf(fabsf(s),1.e-6f));
    float g=sigmoid(s>0.f?v:(s<0.f?-v:0.f));
    if(t==0)gate[row]=g;
    float4 q=mul(read4(value,n*512+t),g);
    float iv=rsqrtf(reduce<512>(sq(q),sums[3])*(1.f/2048)+1.e-6f);
    write4(key,i,apply(q,read4(w.norm_conv,k),iv));
}
template<int Type>
static __device__ __forceinline__ float tap(const void* ptr,int j){
    if constexpr(Type==30)return __uint_as_float(unsigned(static_cast<const unsigned short*>(ptr)[j])<<16);
    if constexpr(Type==1)return __half2float(static_cast<const __half*>(ptr)[j]);
    return static_cast<const float*>(ptr)[j];
}
template<int Type,bool Decode>
static __global__ void causal(int T,const int* pos,const float* normed,const float* value,
        const float* gate,const void* weight,float* residual,float* history){
    int n=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    int b=Decode?n:n/T,t=Decode?0:n-b*T;
    int start=pos[b],p=start+t;
    float acc=0.f;
    #pragma unroll
    for(int k=0;k<4;++k){
        int d=9-k*3;
        float z;
        if(t>=d)z=normed[(n-d)*8192+c];
        else if(p>=d)z=history[(b*ring+(p-d)%ring)*8192+c];
        else z=0.f;
        acc=fmaf(z,tap<Type>(weight,c*4+k),acc);
    }
    const int index=n*8192+c;
    const float gv=__fmul_rn(value[n*2048+(c&2047)],gate[n*4+c/2048]);
    residual[index]+=gv+silu(acc);
    if constexpr(Decode){
        // A single thread reads and replaces each ring coordinate.
        history[(b*ring+(p%ring))*8192+c]=normed[index];
    }
}
static __global__ void commit(int T,const int* pos,const float* normed,float* history){
    int count=T<ring?T:ring,b=blockIdx.y/count,t=T-count+(blockIdx.y%count);
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    history[(b*ring+(pos[b]+t)%ring)*8192+c]=normed[(b*T+t)*8192+c];
}
template<int Type>
static inline void run_ple(cudaStream_t s,int B,int T,PLE w,const int* pos,float* residual,
        float* history,float* key,const float* value,const float* gate){
    dim3 grid(32,B*T);
    if(T==1)causal<Type,true><<<grid,256,0,s>>>(T,pos,key,value,gate,w.conv,residual,history);
    else {
        causal<Type,false><<<grid,256,0,s>>>(T,pos,key,value,gate,w.conv,residual,history);
        commit<<<dim3(32,B*(T<ring?T:ring)),256,0,s>>>(T,pos,key,history);
    }
}
} // detail
#ifdef VF_PROMPT_LAB
} // vfhc
#include "../hc_mad/sink.cuh"
namespace vfhc {
#endif

inline void init(cudaStream_t s,int N,const float* word,float* residual){
    detail::broadcast<<<8*N,256,0,s>>>(word,residual);
}
inline void mix(cudaStream_t s,int N,HC w,const float* residual,float* mixed,float* coeff,float* scratch,bool fast=false){
    float *z=scratch,*gate=z+8192*N,*lo=gate+8192*N,*h=lo+260*N;
    detail::norm<<<4*N,512,0,s>>>(residual,w.norm,z);
#ifdef VF_PROMPT_LAB
    auto* ctx=coeff&&N==512&&vfplan::active(vfplan::dense)
              &&vfplan::ctx&&vfplan::ctx->use_wide ? vfplan::ctx : nullptr;
    if(ctx){
        vf::require(!ctx->wide_request&&!ctx->wide_ready,"nested HC wide");
        ctx->wide_request=lo;
    }
#endif
#ifdef VF_PROMPT_LAB
    if(fast && !coeff && w.down_type==30){
        auto* p=vfplan::ctx;
        if(p&&p->reference){
            vf::mm(s,N,8192,256,z,w.down,30,p->reference);
            vf::check(cudaMemsetAsync(lo,255,N*256*sizeof(float),s),"poison sink");
        }
        vf::require(sink::launch(s,N,8192,256,z,w.down,30,lo,2),"sink shape");
        if(p&&p->reference)
            vfplan::compare<<<N*1,256,0,s>>>(N*256,p->reference,lo,p->errors);
    }else
#endif
    vf::mm(s,N,8192,coeff?260:256,z,w.down,w.down_type,lo);
#ifdef VF_PROMPT_LAB
    if(ctx)ctx->wide_request=nullptr;
    if(ctx&&ctx->wide_ready){
        ctx->wide_ready=false;
        ++ctx->lower_calls;
        if(ctx->reference){
            vf::check(cudaMemsetAsync(h,0xff,256*N*sizeof(float),s),"poison HC low");
            vf::check(cudaMemsetAsync(coeff,0xff,4*N*sizeof(float),s),"poison HC coefficients");
        }
        detail::lower<true,272><<<N,256,0,s>>>(ctx->padded,h,coeff);
        if(ctx->reference){
            float* expected=ctx->reference+260*N;
            float* injection=expected+256*N;
            detail::lower<true><<<N,256,0,s>>>(ctx->reference,expected,injection);
            vfplan::compare<<<512,256,0,s>>>(N*256,expected,h,ctx->errors);
            vfplan::compare<<<8,256,0,s>>>(N*4,injection,coeff,ctx->errors);
            ctx->values+=260*N;
        }
    }else
#endif
    if(coeff)detail::lower<true><<<N,256,0,s>>>(lo,h,coeff);
    else detail::lower<false><<<N,256,0,s>>>(lo,h,nullptr);
#ifdef VF_PROMPT_LAB
    if(fast&&!coeff&&w.up_type==30){
        auto* p=vfplan::ctx;
        if(p&&p->reference){
            vf::mm(s,N,256,8192,h,w.up,30,gate);
            detail::collapse<<<8*N,256,0,s>>>(z,gate,p->reference);
            vf::check(cudaMemsetAsync(mixed,255,N*2048*sizeof(float),s),"poison collapse");
        }
        vf::require(sink::finish(s,N,h,w.up,30,z,mixed,7),"sink finish");
        if(p&&p->reference)
            vfplan::compare<<<8*N,256,0,s>>>(N*2048,p->reference,mixed,p->errors);
        return;
    }
#endif
    vf::mm(s,N,256,8192,h,w.up,w.up_type,gate);
    detail::collapse<<<8*N,256,0,s>>>(z,gate,mixed);
}
inline void combine(cudaStream_t s,int N,float* residual,const float* block,const float* coeff){
    detail::scatter<<<32*N,256,0,s>>>(residual,block,coeff);
}
inline void ple(cudaStream_t s,int B,int T,PLE w,const int* pos,const float* emb,
        float* residual,float* history,float* scratch,bool fast=false){
    int N=B*T;
    float *key=scratch,*value=key+8192*N,*gate=value+2048*N;
#ifdef VF_PROMPT_LAB
    if(fast && true && w.key_type==30){
        auto* p=vfplan::ctx;
        if(p&&p->reference){
            vf::mm(s,N,2048,8192,emb,w.key,30,p->reference);
            vf::check(cudaMemsetAsync(key,255,N*8192*sizeof(float),s),"poison sink");
        }
        vf::require(sink::launch(s,N,2048,8192,emb,w.key,30,key,3),"sink shape");
        if(p&&p->reference)
            vfplan::compare<<<N*32,256,0,s>>>(N*8192,p->reference,key,p->errors);
    }else
#endif
    vf::mm(s,N,2048,8192,emb,w.key,w.key_type,key);
#ifdef VF_PROMPT_LAB
    if(fast && true && w.value_type==30){
        auto* p=vfplan::ctx;
        if(p&&p->reference){
            vf::mm(s,N,2048,2048,emb,w.value,30,p->reference);
            vf::check(cudaMemsetAsync(value,255,N*2048*sizeof(float),s),"poison sink");
        }
        vf::require(sink::launch(s,N,2048,2048,emb,w.value,30,value,4),"sink shape");
        if(p&&p->reference)
            vfplan::compare<<<N*8,256,0,s>>>(N*2048,p->reference,value,p->errors);
    }else
#endif
    vf::mm(s,N,2048,2048,emb,w.value,w.value_type,value);
    detail::pregate<<<4*N,512,0,s>>>(key,value,residual,w,gate);
    switch(w.conv_type){
        case 30:detail::run_ple<30>(s,B,T,w,pos,residual,history,key,value,gate);break;
        case 1:detail::run_ple<1>(s,B,T,w,pos,residual,history,key,value,gate);break;
        case 0:detail::run_ple<0>(s,B,T,w,pos,residual,history,key,value,gate);break;
        default:throw std::invalid_argument("unsupported PLE convolution type");
    }
}
inline void eh(cudaStream_t s,int N,EH w,const float* word,const float* hidden,float* residual,float* scratch){
    detail::eword<<<N,512,0,s>>>(word,w.enorm,scratch);
    detail::ehnorm<<<N,1024,0,s>>>(hidden,w.hnorm,scratch);
    vf::mm(s,N*4,4096,2048,scratch,w.proj,w.type,residual);
}
} // namespace vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

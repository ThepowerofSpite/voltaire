#pragma once
// Optional exactness candidates for target Q8_0 HC only.
// Benchmark against mix() compiled with the same floating point settings.
#include "../mm.cuh"
#include "hc.cuh"
namespace vfhc {
namespace accelerated {
using vf::QuantRow;
using vf::Byte;
static_assert(sizeof(QuantRow)==36,"Q8 activation format");
// All workspace offsets are in F32 words. One QuantRow occupies nine.
inline constexpr std::size_t quant_words=sizeof(QuantRow)/sizeof(float);
static_assert(quant_words==9&&sizeof(QuantRow)%sizeof(float)==0);
static_assert(8192/32*quant_words==2304 && 2304<=8192,"quantized residual must fit under gate");
static_assert(256/32*quant_words==72 && 16384+260+72<=scratch_floats(1),"quantized low must fit after lo");
static_assert(16384+260+256<=scratch_floats(1),"reference low must fit after lo");
static_assert(alignof(QuantRow)<=alignof(float),"unaligned quantized scratch");
static __device__ __forceinline__ unsigned encode(float x,float a,float d){
    return a==0.f?0u:(unsigned(int(roundf(x/d)))&255u);
}
static __device__ __forceinline__ void packed4(QuantRow* dest,int i,float4 x){
    // One eight-lane subwarp covers the same 32 inputs as vf::aq.
    float a=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
    #pragma unroll
    for(int d=4;d;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,d,8));
    float d=a/127.f;
    auto& q=dest[i>>3];
    if(!(i&7))q.d=__half2float(__float2half_rn(d));
    q.q[i&7]=int(encode(x.x,a,d)|(encode(x.y,a,d)<<8)|(encode(x.z,a,d)<<16)|(encode(x.w,a,d)<<24));
}
static __global__ void start(const float* residual,const float* gain,float* z,QuantRow* quant){
    __shared__ float partial[16];
    int i=blockIdx.x*512+threadIdx.x;
    float4 v=detail::read4(residual,i);
    float inv=rsqrtf(detail::reduce<512>(detail::sq(v),partial)*(1.f/2048)+1.e-6f);
    v=detail::apply(v,detail::read4(gain,i&2047),inv);
    detail::write4(z,i,v);
    packed4(quant,i,v);
}
static __global__ void intermediate(const float* lo,QuantRow* low,float* coeff){
    int n=blockIdx.x,t=threadIdx.x;
    float4 a=detail::read4(lo,n*65+t);
    float4 h=make_float4(detail::silu(.25f*a.x),detail::silu(.25f*a.y),
                         detail::silu(.25f*a.z),detail::silu(.25f*a.w));
    packed4(low,n*64+t,h);
    if(t<4)coeff[n*4+t]=2.f*detail::sigmoid(.25f*lo[n*260+256+t]);
}
template<int Tile>
static __global__ void serial_low(int N,const QuantRow* q,const Byte* W,float* out){
    int row=blockIdx.x,l=threadIdx.x,n0=blockIdx.y*Tile;
    float accum[Tile]={};
    #pragma unroll 8
    for(int j=0;j<32;++j){
        const Byte* p=W+(row*32+j)*272;
        #pragma unroll
        for(int i=0;i<Tile;++i){
            int n=n0+i;
            if(n<N)accum[i]+=vf::packed8<8>(p,q+n*256+j*8,l);
        }
    }
    #pragma unroll
    for(int i=0;i<Tile;++i){
        float a=vf::warpSum(accum[i]);
        if(!l&&n0+i<N)out[(n0+i)*260+row]=a;
    }
}
// Eight warps prepare all 32 sequential terms of each original lane. One
// warp consumes them in the same order. Explicitly check both possible
// contractions against the compiled native path before choosing a variant.
template<int Tile,bool Fused>
static __global__ void panel_low(int N,const QuantRow* q,const Byte* W,float* out){
    __shared__ float products[Tile][32][32];
    __shared__ int dots[Tile][32][32];
    int row=blockIdx.x,l=threadIdx.x&31,warp=threadIdx.x>>5,n0=blockIdx.y*Tile;
    int g=l>>2,b=(l&3)*2;
    #pragma unroll
    for(int j=warp;j<32;j+=8){
        const Byte* p=W+(row*32+j)*272+34*g;
        int r=int(vf::read4(p+2+4*b)),s=int(vf::read4(p+6+4*b));
        float scale=vf::halfat(p);
        #pragma unroll
        for(int i=0;i<Tile;++i){
            int n=n0+i;
            if(n<N){
                const auto& v=q[n*256+j*8+g];
                products[i][j][l]=scale*v.d;
                dots[i][j][l]=__dp4a(s,v.q[b+1],__dp4a(r,v.q[b],0));
            }
        }
    }
    __syncthreads();
    if(warp<Tile&&n0+warp<N){
        float a=0.f;
        #pragma unroll
        for(int j=0;j<32;++j){
            float x=products[warp][j][l],y=float(dots[warp][j][l]);
            if constexpr(Fused)a=fmaf(x,y,a);
            else a=__fadd_rn(a,__fmul_rn(x,y));
        }
        a=vf::warpSum(a);
        if(!l)out[(n0+warp)*260+row]=a;
    }
}
// Four warps load four corresponding HC stream rows and immediately
// consume the gates. Product order follows collapse().
template<int Tile>
static __global__ void four_warp(int N,const QuantRow* h,const Byte* W,const float* z,float* mixed){
    __shared__ float gate[4][Tile];
    int j=blockIdx.x,l=threadIdx.x&31,r=threadIdx.x>>5,n0=blockIdx.y*Tile;
    auto* p=W+(j+2048*r)*272;
    #pragma unroll
    for(int t=0;t<Tile;++t){
        if(n0+t<N){
            float a=vf::warpSum(vf::packed8<8>(p,h+(n0+t)*8,l));
            if(!l)gate[r][t]=detail::sigmoid(a);
        }
    }
    __syncthreads();
    if(threadIdx.x<Tile&&n0+int(threadIdx.x)<N){
        int t=threadIdx.x,n=n0+t;
        float v=0.f;
        #pragma unroll
        for(int u=0;u<4;++u)v=fmaf(z[n*8192+u*2048+j],gate[u][t],v);
        mixed[n*2048+j]=.25f*v;
    }
}
template<int Tile>
static __global__ void one_warp(int N,const QuantRow* h,const Byte* W,const float* z,float* mixed){
    int j=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31,n0=blockIdx.y*Tile;
    float v[Tile]={};
    #pragma unroll
    for(int r=0;r<4;++r){
        auto* p=W+(j+2048*r)*272;
        #pragma unroll
        for(int t=0;t<Tile;++t){
            int n=n0+t;
            if(n<N){
                float a=vf::warpSum(vf::packed8<8>(p,h+n*8,l));
                if(!l)v[t]=fmaf(z[n*8192+r*2048+j],detail::sigmoid(a),v[t]);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;++t)if(!l&&n0+t<N)mixed[(n0+t)*2048+j]=.25f*v[t];
}
template<int Tile>
static inline void run(cudaStream_t s,int N,HC w,const float* x,float* out,float* coeff,float* scratch,int low,int high){
    const Byte* d=static_cast<const Byte*>(w.down);
    const Byte* u=static_cast<const Byte*>(w.up);
    float *z=scratch,*gate=z+8192*N,*lo=gate+8192*N;
    // The quantized RMS data is dead when the up output appears. The
    // smaller quantized SiLU buffer never overlaps the low result.
    auto *q=reinterpret_cast<QuantRow*>(gate),*h=reinterpret_cast<QuantRow*>(lo+260*N);
    start<<<4*N,512,0,s>>>(x,w.norm,z,q);
    const int tiles=(N+Tile-1)/Tile;
    if(low==0)vf::quant_mm<8,Tile><<<dim3(65,tiles),128,0,s>>>(N,8192,260,q,d,lo);
    else if(low==1)serial_low<Tile><<<dim3(260,tiles),32,0,s>>>(N,q,d,lo);
    else {
        constexpr int L=Tile<2?1:2;
        dim3 grid(260,(N+L-1)/L);
        if(low==2)panel_low<L,true><<<grid,256,0,s>>>(N,q,d,lo);
        else panel_low<L,false><<<grid,256,0,s>>>(N,q,d,lo);
    }
    intermediate<<<N,64,0,s>>>(lo,h,coeff);
    if(high==0){
        vf::quant_mm<8,Tile><<<dim3(2048,tiles),128,0,s>>>(N,256,8192,h,u,gate);
        detail::collapse<<<8*N,256,0,s>>>(z,gate,out);
    } else if(high==1)four_warp<Tile><<<dim3(2048,tiles),128,0,s>>>(N,h,u,z,out);
    else one_warp<Tile><<<dim3(512,tiles),128,0,s>>>(N,h,u,z,out);
}
} // accelerated
inline void fast_mix(cudaStream_t s,int N,HC w,const float* residual,float* mixed,float* coeff,
                     float* scratch,int low=0,int high=0){
    if(!coeff||w.down_type!=8||w.up_type!=8)return mix(s,N,w,residual,mixed,coeff,scratch);
    if(N==1)return accelerated::run<1>(s,N,w,residual,mixed,coeff,scratch,low,high);
    if(N==2)return accelerated::run<2>(s,N,w,residual,mixed,coeff,scratch,low,high);
    return accelerated::run<4>(s,N,w,residual,mixed,coeff,scratch,low,high);
}
} // namespace vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

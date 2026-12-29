#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace sidecar {
using U=unsigned;
using Q=unsigned long long;
constexpr int V=248320,K=2048,groups=K/32,W=K/8;
constexpr double bias=4503599627370496.0;
constexpr U radix_mask=(1U<<17)-1;
enum Base { Solo,Stream,Tensor };
enum Extra { Nil, Integer, Dot4, Single, Double, Exp2, Rsqrt, Hmma, Packed, ByteDot };
struct Input {
    const uint4* code;
    const uint4* x;
    const double* packed;
    const unsigned* dot;
    int* out;
    uint4* aux;
};
__device__ __host__ inline U hash(U a){
    a+=0x9e3779b9u;a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;return a^(a>>16);
}
__device__ __host__ inline int query(int n,int j){return int(hash(6775+n*K+j)%255)-127;}
__device__ __host__ inline int local(int tid){
    return (tid&~31)+((tid&15)>>2)*8+(tid&3)+((tid&16)>>2);
}
__device__ __host__ inline int row_lane(int row){
    int t=row&31;return (row&~31)+(t&3)+4*(t>>3)+16*((t>>2)&1);
}
__device__ __host__ inline U raw(int row,int column){return hash(U(row*W+column));}
__device__ __host__ inline U rotate(U word){return (word<<6)|(word>>26);}
__device__ __host__ inline int digit(U word,int j){return 16+int((word>>((j>>1)*4+(j&1)*16))&15);}
static __global__ void initialize(uint4* data){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    for(int i=t;i<V*groups;i+=blockDim.x*gridDim.x){
        int tile=i/(32*groups),g=(i>>5)%groups,l=i&31,row=local(tile*32+l);
        U a[4];
        #pragma unroll
        for(int j=0;j<4;++j)a[j]=rotate(raw(row,g*4+j));
        data[i]=make_uint4(a[0],a[1],a[2],a[3]);
    }
}
static __device__ __forceinline__ void mma(float (&c)[8],uint2 a,uint2 b){
    asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
        "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
      : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
}
static __device__ __forceinline__ unsigned pair(U q,int shift){
    return (__funnelshift_r(q,q,shift)&0x03c003c0u)|0x4c004c00u;
}
static __device__ __forceinline__ unsigned halves(float v){
    half2 h=__float2half2_rn(v);
    return *reinterpret_cast<U*>(&h);
}
struct ExtraAcc {
    unsigned i[4];
    float f[4];
    double d[4];
    float m[8];
};
template<Extra E,int R>
static __device__ __forceinline__ void other(ExtraAcc& a,unsigned seed,unsigned x,unsigned y){
    if constexpr(E==Hmma){
        unsigned t=halves(1.f+float((seed>>5)&3));
        uint2 left=make_uint2(0x3c003c00u,0x3c003c00u),right=make_uint2(t,t);
        #pragma unroll
        for(int r=0;r<R;++r)mma(a.m,left,right);
    }else if constexpr(E!=Nil&&E!=Packed&&E!=ByteDot){
        static_assert(R%4==0);
        #pragma unroll
        for(int j=0;j<R;++j){
            constexpr int tracks=4;
            int k=j%tracks;
            if constexpr(E==Integer)
                asm volatile("mad.lo.u32 %0,%1,%2,%0;":"+r"(a.i[k]):"r"(x+U(k)),"r"(y));
            if constexpr(E==Dot4){
                int p=int(a.i[k]);
                asm volatile("dp4a.s32.s32 %0,%1,%2,%0;":"+r"(p):"r"(x+U(k)),"r"(y));
                a.i[k]=U(p);
            }
            if constexpr(E==Single){
                float m=float(1+(x&7)+k),v=float(1+(y&7));
                asm volatile("fma.rn.f32 %0,%1,%2,%0;":"+f"(a.f[k]):"f"(m),"f"(v));
            }
            if constexpr(E==Double){
                double m=double(1+(x&7)+k),v=double(1+(y&7));
                asm volatile("fma.rn.f64 %0,%1,%2,%0;":"+d"(a.d[k]):"d"(m),"d"(v));
            }
            if constexpr(E==Exp2){
                float v;
                asm volatile("ex2.approx.f32 %0, %1;":"=f"(v):"f"(a.f[k]));
                a.f[k]=fmaf(v,-.5f,float(k+(seed&7))*.03125f);
            }
            if constexpr(E==Rsqrt){
                float v;
                asm volatile("rsqrt.approx.f32 %0, %1;":"=f"(v):"f"(a.f[k]));
                a.f[k]=fmaf(v,.5f,1.f+float(k+(seed&7))*.03125f);
            }
        }
    }
}
static __device__ __forceinline__ void polynomial(ExtraAcc& a,const U (&words)[4],const double* x){
    // Each 17-bit field is bounded by 16*31*254=125984. Adding exact
    // products to 2^52 leaves the three integer coefficients in the mantissa.
    #pragma unroll
    for(int h=0;h<2;++h){
        double acc=bias;
        #pragma unroll
        for(int i=0;i<16;++i){
            U v=words[2*h+i/8];
            int shift=(i%8/2)*4+(i&1)*16;
            U z=__funnelshift_r(v,v,(shift+6)&31);
            double w=__hiloint2double(int(0x40300000u|((z&15u)<<16)),0);
            acc=__fma_rn(w,__ldg(x+h*16+i),acc);
        }
        Q bits=__double_as_longlong(acc);
        #pragma unroll
        for(int r=0;r<3;++r)a.i[r]+=U(bits>>(r*17))&radix_mask;
    }
}
static __device__ __forceinline__ void bytes(ExtraAcc& a,const U (&words)[4],const U* dot){
    #pragma unroll
    for(int i=0;i<4;++i){
        U q=__funnelshift_r(words[i],words[i],6);
        #pragma unroll
        for(int j=0;j<2;++j){
            U w=((q>>(4*j))&0x0f0f0f0fu)|0x10101010u;
            #pragma unroll
            for(int r=0;r<3;++r)a.i[r]=__dp4a(w,__ldg(dot+r*(K/4)+2*i+j),a.i[r]);
        }
    }
}
template<Base B,Extra E,int R>
static __global__ __launch_bounds__(128) void run(Input h){
    int tid=blockIdx.x*128+threadIdx.x,lane=tid&31,tile=tid>>5;
    U seed=U(tid)&255,x=hash(seed),y=hash(seed+3491);
    U parity[4]={};
    float c[8]={};
    ExtraAcc extra{};
    if constexpr(E==Exp2||E==Rsqrt)for(int k=0;k<4;++k)extra.f[k]=1.f;
    #pragma unroll 1
    for(int g=0;g<groups;++g){
        U w[4]={};
        if constexpr(B!=Solo||E==Packed||E==ByteDot){
            uint4 a=__ldg(h.code+(tile*groups+g)*32+lane);
            w[0]=a.x;w[1]=a.y;w[2]=a.z;w[3]=a.w;
        }
        if constexpr(B==Stream){
            #pragma unroll
            for(int k=0;k<4;++k)parity[k]^=w[k];
        }
        if constexpr(B==Tensor){
            int t=(lane&3)+4*(lane>>4);
            #pragma unroll
            for(int j=0;j<4;++j){
                uint4 e=__ldg(h.x+g*32+j*8+t);
                mma(c,make_uint2(e.x,e.y),make_uint2(pair(w[j],0),pair(w[j],4)));
                mma(c,make_uint2(e.z,e.w),make_uint2(pair(w[j],8),pair(w[j],12)));
            }
        }
        other<E,R>(extra,seed,x,y);
        if constexpr(E==Packed)polynomial(extra,w,h.packed+g*32);
        if constexpr(E==ByteDot)bytes(extra,w,h.dot+g*8);
    }
    if constexpr(B==Stream)
        reinterpret_cast<uint4*>(h.out)[tid]=make_uint4(parity[0],parity[1],parity[2],parity[3]);
    if constexpr(B==Tensor){
        #pragma unroll
        for(int j=0;j<8;j+=2){
            int target=(lane&1)+(lane>>4)*4+(j&2);
            int row=tile*32+((lane&15)>>2)*8+(lane&2)+(j&4);
            *reinterpret_cast<int2*>(h.out+target*V+row)=make_int2(int(c[j]),int(c[j+1]));
        }
    }
    #pragma unroll
    for(int k=0;k<4;++k){
        if constexpr(E==Single)extra.i[k]=U(extra.f[k]);
        if constexpr(E==Double)extra.i[k]=U(extra.d[k]);
        if constexpr(E==Exp2||E==Rsqrt)extra.i[k]=__float_as_uint(extra.f[k]);
        if constexpr(E==Hmma)extra.i[k]=U(extra.m[2*k]+extra.m[2*k+1]);
    }
    h.aux[tid]=make_uint4(extra.i[0],extra.i[1],extra.i[2],extra.i[3]);
}
} // sidecar
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

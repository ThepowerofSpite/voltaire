#pragma once
#include "head.cuh"
// Native Volta warp-level integer-valued tensor contractions. The old scalar
// path remains a bitwise checker for the complete score and radius arrays.
namespace vhtensor {
using namespace vfhead;
namespace hm {
#ifdef VF_HEAD_DIRECT
constexpr bool direct=true;
#else
constexpr bool direct=false;
#endif
static __device__ __forceinline__ void mma(float (&c)[8],uint2 a,uint2 b){
    asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
        "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
      : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
}
template<int Bits,bool Direct=direct>
static __device__ __forceinline__ unsigned digits(unsigned d,int shift){
    if constexpr(Direct){
        // Each half denotes the exact integer (2^Bits + digit). Packed
        // rotation aligns the first digit with the leading mantissa bits.
        constexpr unsigned mask=(((1u<<Bits)-1)<<(10-Bits))*0x00010001u;
        constexpr unsigned exponent=((15u+Bits)<<10)*0x00010001u;
        return (__funnelshift_r(d,d,shift)&mask)|exponent;
    }
    constexpr unsigned mask=((1u<<Bits)-1)*0x00010001u;
    unsigned pack=((d>>shift)&mask)|0x64006400u;
    auto a=__hsub2(*reinterpret_cast<half2*>(&pack),__float2half2_rn(1024.f));
    return *reinterpret_cast<unsigned*>(&a);
}
template<int Bits,int Tiles,int Unroll,bool Direct=direct>
static __global__ __launch_bounds__(128) void screen(View v,int n,float inverse){
    static_assert(Bits==1||Bits==2||Bits==4);
    constexpr int L=(1<<Bits)-1+(Direct?(2<<Bits):0);
    int lane=threadIdx.x&31;
    int tile=blockIdx.x*4+(threadIdx.x>>5);
    int n0=blockIdx.y*Tiles*8;
    int query=(lane&3)+4*(lane>>4);
    float c[Tiles][8]={};
    const unsigned* src=v.code+tile*K*Bits+lane*Bits;
    const uint4* act=reinterpret_cast<const uint4*>(v.qz)+n0*(K/8);
    #pragma unroll Unroll
    for(int g=0;g<K/32;++g){
        unsigned code[Bits];
        if constexpr(Bits==4){
            uint4 z=__ldg(reinterpret_cast<const uint4*>(src)+32*g);
            code[0]=z.x;code[1]=z.y;code[2]=z.z;code[3]=z.w;
        }else if constexpr(Bits==2){
            uint2 z=__ldg(reinterpret_cast<const uint2*>(src)+32*g);
            code[0]=z.x;code[1]=z.y;
        }else code[0]=__ldg(src+32*g);
        #pragma unroll
        for(int j=0;j<4;++j){
            unsigned word=code[(j*Bits)/4];
            int shift=(j*Bits%4)*4;
            uint2 b0=make_uint2(digits<Bits,Direct>(word,shift),digits<Bits,Direct>(word,shift+Bits));
            uint2 b1=make_uint2(digits<Bits,Direct>(word,shift+2*Bits),digits<Bits,Direct>(word,shift+3*Bits));
            #pragma unroll
            for(int u=0;u<Tiles;++u){
                int ix=n0+8*u+query<n?query:0;
                auto a=__ldg(act+u*K+g*32+j*8+ix);
                mma(c[u],make_uint2(a.x,a.y),b0);
                mma(c[u],make_uint2(a.z,a.w),b1);
            }
        }
    }
    #pragma unroll
    for(int u=0;u<Tiles;++u){
        #pragma unroll
        for(int j=0;j<8;j+=2){
            int y=n0+8*u+(lane&1)+4*(lane>>4)+(j&2);
            int x=tile*32+((lane&15)>>2)*8+(lane&2)+(j&4);
            if(y>=n)continue;
            Meta p=v.in[y];
            float z[2],r[2];
            #pragma unroll
            for(int t=0;t<2;++t){
                Meta w=v.row[x+t];
                z[t]=(w.scale*p.scale*inverse)*(2.f*c[u][j+t]-L*p.aux);
                r[t]=(fmaf(w.error,p.norm,w.aux*p.error)+.0002f*w.norm*p.norm)*1.0002f*inverse+1.e-15f;
            }
            *reinterpret_cast<float2*>(v.score+y*v.rows+x)=make_float2(z[0],z[1]);
            *reinterpret_cast<float2*>(v.radius+y*v.rows+x)=make_float2(r[0],r[1]);
        }
    }
}
} // hm
template<bool Expanded,int Bits>
inline void build(cudaStream_t stream,View v,bool walsh){
    vfhead::detail::project<false,Expanded,Bits,true,(hm::direct?10-Bits:0)><<<V,256,0,stream>>>(v,walsh);
}
template<bool Expanded,int Bits>
inline void predict(cudaStream_t stream,View v,const float* x,int n,bool walsh,int tile=16){
    vf::aq<<<8*n,256,0,stream>>>(x,v.qx,n*64);
    vfhead::detail::project<true,Expanded,Bits,true><<<n,256,0,stream>>>(v,walsh);
    float inv=walsh?1.f/2048.f:1.f;
    if(n<=8||tile==8)
        hm::screen<Bits,1,2><<<dim3(V/128,(n+7)/8),128,0,stream>>>(v,n,inv);
    else hm::screen<Bits,2,1><<<V/128,128,0,stream>>>(v,n,inv);
    vf::argmax<true><<<dim3(blocks,n),256,0,stream>>>(v.score,v.index,v.value,v.pivot);
    vf::argmax<false><<<dim3(1,n),256,0,stream>>>(v.score,v.index,v.value,v.pivot);
    vfhead::detail::anchor<Expanded><<<n,32,0,stream>>>(v);
}
using vfhead::verify;
template<bool Expanded,int Bits>
inline void select(cudaStream_t stream,View v,const float* x,int n,bool walsh,float eta,int tile=16){
    vhtensor::predict<Expanded,Bits>(stream,v,x,n,walsh,tile);
    vfhead::verify<Expanded>(stream,v,n,eta);
}
} // vhtensor
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

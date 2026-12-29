#pragma once
#include "../head/native.cuh"
#include "compute.cuh"
namespace vfside {
using vfhead::K;
using vfhead::V;
using vfhead::Meta;
using vfhead::View;
using vfhead::blocks;
using U=unsigned;
using Full=vfnativehead::Head<4,true>;
// The original 32-bit word contains digit j at 4*(j/2)+16*(j&1).
// Reading each byte's lower and upper nibble creates the two dp4a orders
// 0 4 1 5 and 2 6 3 7, respectively. Query quantization is unchanged.
static __global__ void pack_signed(const int* __restrict__ qz,int* __restrict__ dst) {
    int i=threadIdx.x,r=blockIdx.x;
    auto a=__ldg(reinterpret_cast<const uint4*>(qz)+K+i*8+r);
    auto* values=reinterpret_cast<const half*>(&a);
    U q[8];
    #pragma unroll
    for(int j=0;j<8;++j)q[j]=U(__half2int_rn(values[j]))&255;
    U lo=q[0]|(q[4]<<8)|(q[1]<<16)|(q[5]<<24);
    U hi=q[2]|(q[6]<<8)|(q[3]<<16)|(q[7]<<24);
    reinterpret_cast<uint2*>(dst)[r*(K/8)+i]=make_uint2(lo,hi);
}
static __device__ __forceinline__ float2 score_radius(Meta w,Meta p,float c){
    float a=(w.scale*p.scale*(1.f/K))*(2.f*c-47.f*p.aux);
    float z=(fmaf(w.error,p.norm,w.aux*p.error)+.0002f*w.norm*p.norm)*1.0002f*(1.f/K)+1.e-15f;
    return make_float2(a,z);
}
template<int R>
static __global__ __launch_bounds__(128) void mixed(View v,const int* __restrict__ query) {
    static_assert(R>0&&R<=8);
    int tid=blockIdx.x*128+threadIdx.x,lane=tid&31,tile=tid>>5;
    int idx=(lane&3)+4*(lane>>4);
    float c[8]={};
    int d[R]={};
    #pragma unroll 1
    for(int g=0;g<K/32;++g){
        uint4 z=__ldg(reinterpret_cast<const uint4*>(v.code)+(tile*(K/32)+g)*32+lane);
        U words[4]={z.x,z.y,z.z,z.w};
        #pragma unroll
        for(int j=0;j<4;++j){
            uint4 a=__ldg(reinterpret_cast<const uint4*>(v.qz)+g*32+j*8+idx);
            sidecar::mma(c,make_uint2(a.x,a.y),make_uint2(sidecar::pair(words[j],0),sidecar::pair(words[j],4)));
            sidecar::mma(c,make_uint2(a.z,a.w),make_uint2(sidecar::pair(words[j],8),sidecar::pair(words[j],12)));
        }
        #pragma unroll
        for(int h=0;h<2;++h) {
            int t[4];
            #pragma unroll
            for(int j=0;j<2;++j) {
                U b=__funnelshift_r(words[2*h+j],words[2*h+j],6);
                t[2*j]=int(b&0x0f0f0f0fu);
                t[2*j+1]=int((b>>4)&0x0f0f0f0fu);
            }
            #pragma unroll
            for(int r=0;r<R;++r) {
                int4 u=__ldg(reinterpret_cast<const int4*>(query)+r*(K/16)+g*2+h);
                d[r]=__dp4a(t[0],u.x,d[r]);
                d[r]=__dp4a(t[1],u.y,d[r]);
                d[r]=__dp4a(t[2],u.z,d[r]);
                d[r]=__dp4a(t[3],u.w,d[r]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<8;j+=2){
        int y=(lane&1)+4*(lane>>4)+(j&2);
        int x=tile*32+((lane&15)>>2)*8+(lane&2)+(j&4);
        Meta p=v.in[y];
        auto a=score_radius(v.row[x],p,c[j]),b=score_radius(v.row[x+1],p,c[j+1]);
        *reinterpret_cast<float2*>(v.score+y*v.rows+x)=make_float2(a.x,b.x);
        *reinterpret_cast<float2*>(v.radius+y*v.rows+x)=make_float2(a.y,b.y);
    }
    int x=sidecar::local(tid);
    Meta w=v.row[x];
    #pragma unroll
    for(int r=0;r<R;++r) {
        int y=r+8;
        Meta p=v.in[y];
        // Recenter exactly. 31*127*2048 < 2^24. No rounding before score_radius.
        auto a=score_radius(w,p,float(d[r])+16.f*p.aux);
        v.score[y*v.rows+x]=a.x;
        v.radius[y*v.rows+x]=a.y;
    }
}
template<int R>
inline void screen(cudaStream_t s,View v,int* query){
    pack_signed<<<R,K/8,0,s>>>(v.qz,query);
    mixed<R><<<v.rows/128,128,0,s>>>(v,query);
}
template<int R>
inline void select(cudaStream_t s,const Full& h,const float* x,int* query,int* ids,float* scores){
    constexpr int n=R+8;
    const auto& v=h.v;
    vf::aq<<<8*n,256,0,s>>>(x,v.qx,n*64);
    vfhead::detail::project<true,false,4,true><<<n,256,0,s>>>(v,true);
    screen<R>(s,v,query);
    vfnativehead::ops::stage<<<dim3(blocks,n),256,0,s>>>(v);
    vfnativehead::ops::choose<<<n,32,0,s>>>(v);
    if(h.expanded)vfhead::detail::anchor<true><<<n,32,0,s>>>(v);
    else vfhead::detail::anchor<false><<<n,32,0,s>>>(v);
    h.verify(s,n);
    h.merge(s,n,nullptr,ids,scores);
}
} // namespace vfside
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

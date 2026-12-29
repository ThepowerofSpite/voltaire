#pragma once
#include "mix.cuh"
// Static shapes and upward-rounded bounds for strict inference.
namespace edge {
using vfhead::K;
using vfhead::V;
using vfhead::blocks;
using vfhead::Meta;
using vfhead::View;
using vfside::Full;
using U=unsigned;
static __device__ __forceinline__ Meta meta(const Meta* p,int i) {
    auto z=__ldg(reinterpret_cast<const float4*>(p)+i);
    return Meta{z.x,z.y,z.z,z.w};
}
static __device__ __forceinline__ U pack(float2 s){
    auto z=__float2half_rn(s.x),b=__float2half_ru(__fadd_rn(s.x,s.y));
    return U(__half_as_ushort(z))|(U(__half_as_ushort(b))<<16);
}
static __device__ __forceinline__ float approx(U h){return __half2float(__ushort_as_half((unsigned short)h));}
static __device__ __forceinline__ float upper(U h){return __half2float(__ushort_as_half((unsigned short)(h>>16)));}
template<bool Tiny>static __device__ __forceinline__ void store2(View v,int n,int i,float2 a,float2 b){
    if constexpr(Tiny)*reinterpret_cast<uint2*>(v.score+n*v.rows+i)=make_uint2(pack(a),pack(b));
    else {
        *reinterpret_cast<float2*>(v.score+n*v.rows+i)=make_float2(a.x,b.x);
        *reinterpret_cast<float2*>(v.radius+n*v.rows+i)=make_float2(a.y,b.y);
    }
}
template<bool Tiny>static __device__ __forceinline__ void store(View v,int n,int i,float2 a){
    if constexpr(Tiny)reinterpret_cast<U*>(v.score)[n*v.rows+i]=pack(a);
    else {
        v.score[n*v.rows+i]=a.x;
        v.radius[n*v.rows+i]=a.y;
    }
}
template<int N,int Tail,bool Tiny,int Unroll>
static __global__ __launch_bounds__(128) void project(View v,const int* bytes){
    constexpr int H=(N-Tail+7)/8;
    static_assert(N>=1&&N<=16);
    static_assert(Tail==0||(N<=8&&Tail==N)||(N>8&&Tail==N-8));
    int tid=blockIdx.x*128+threadIdx.x,lane=tid&31,tile=tid>>5;
    int idx=N==1?0:(lane&3)+4*(lane>>4);
    float c[H?H:1][8]={};int d[Tail?Tail:1]={};
    #pragma unroll Unroll
    for(int g=0;g<K/32;++g){
        uint4 z=__ldg(reinterpret_cast<const uint4*>(v.code)+(tile*(K/32)+g)*32+lane);
        U words[4]={z.x,z.y,z.z,z.w};
        if constexpr(H){
            #pragma unroll
            for(int j=0;j<4;++j){
                auto b=make_uint2(sidecar::pair(words[j],0),sidecar::pair(words[j],4));
                auto e=make_uint2(sidecar::pair(words[j],8),sidecar::pair(words[j],12));
                #pragma unroll
                for(int t=0;t<H;++t){
                    int ix=t*8+idx<N?idx:0;
                    uint4 a=__ldg(reinterpret_cast<const uint4*>(v.qz)+t*K+g*32+j*8+ix);
                    sidecar::mma(c[t],make_uint2(a.x,a.y),b);
                    sidecar::mma(c[t],make_uint2(a.z,a.w),e);
                }
            }
        }
        if constexpr(Tail) {
            #pragma unroll
            for(int h=0;h<2;++h){
                int t[4];
                #pragma unroll
                for(int j=0;j<2;++j){
                    U b=__funnelshift_r(words[2*h+j],words[2*h+j],6);
                    t[2*j]=int(b&0x0f0f0f0fu);t[2*j+1]=int((b>>4)&0x0f0f0f0fu);
                }
                #pragma unroll
                for(int r=0;r<Tail;++r) {
                    int4 u=__ldg(reinterpret_cast<const int4*>(bytes)+r*(K/16)+g*2+h);
                    d[r]=__dp4a(t[0],u.x,d[r]);d[r]=__dp4a(t[1],u.y,d[r]);
                    d[r]=__dp4a(t[2],u.z,d[r]);d[r]=__dp4a(t[3],u.w,d[r]);
                }
            }
        }
    }
    if constexpr(H) {
        #pragma unroll
        for(int pair=0;pair<2;++pair) {
            int x=tile*32+((lane&15)>>2)*8+(lane&2)+pair*4;
            auto a=meta(v.row,x),b=meta(v.row,x+1);
            #pragma unroll
            for(int t=0;t<H;++t) {
                #pragma unroll
                for(int j=0;j<4;j+=2){
                    int y=8*t+(lane&1)+4*(lane>>4)+j;
                    if(y>=N)continue;
                    auto m=meta(v.in,y);
                    store2<Tiny>(v,y,x,vfside::score_radius(a,m,c[t][4*pair+j]),vfside::score_radius(b,m,c[t][4*pair+j+1]));
                }
            }
        }
    }
    if constexpr(Tail) {
        int x=sidecar::local(tid);
        auto a=meta(v.row,x);
        #pragma unroll
        for(int r=0;r<Tail;++r){
            int y=N-Tail+r;
            auto m=meta(v.in,y);
            store<Tiny>(v,y,x,vfside::score_radius(a,m,float(d[r])+16.f*m.aux));
        }
    }
}
static __global__ void one_query(const int* qz,int* out){
    int j=threadIdx.x;
    uint4 a=__ldg(reinterpret_cast<const uint4*>(qz)+j*8+blockIdx.x);
    U q[8];
    #pragma unroll
    for(int k=0;k<8;++k)q[k]=U(__half2int_rn(reinterpret_cast<half*>(&a)[k]))&255;
    U l=q[0]|(q[4]<<8)|(q[1]<<16)|(q[5]<<24);
    U u=q[2]|(q[6]<<8)|(q[3]<<16)|(q[7]<<24);
    reinterpret_cast<uint2*>(out)[blockIdx.x*(K/8)+j]=make_uint2(l,u);
}
static __global__ void stage(View v){
    int n=blockIdx.y,r=blockIdx.x;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    float a=-CUDART_INF_F;int k=V;
    for(int i=r*256+threadIdx.x;i<v.rows;i+=blocks*256) {
        float x=approx(reinterpret_cast<U*>(v.score)[n*v.rows+i]);
        if(x>a||(x==a&&i<k)){a=x;k=i;}
    }
    vf::max_pair(a,k);
    __shared__ float val[8];__shared__ int id[8];
    if(!lane){val[warp]=a;id[warp]=k;}
    __syncthreads();
    if(!warp){
        a=lane<8?val[lane]:-CUDART_INF_F;
        k=lane<8?id[lane]:V;
        vf::max_pair(a,k);
        if(!lane){v.index[n*blocks+r]=k;v.value[n*blocks+r]=a;}
    }
}
static __global__ void filter(View v,const float* peer){
    int n=blockIdx.y,i=blockIdx.x*256+threadIdx.x,lane=threadIdx.x&31;
    float u=upper(reinterpret_cast<U*>(v.score)[n*v.rows+i]),pivot=v.lower[n];
    if(peer)pivot=fmaxf(pivot,peer[n]);
    bool keep=i==v.pivot[n]||!(u<pivot);
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if(mask){
        int base=0;
        if(!lane)base=atomicAdd(v.count+n,__popc(mask));
        int pos=__shfl_sync(0xffffffffu,base,0)+__popc(mask&((1u<<lane)-1));
        if(keep&&pos<v.list_pitch)v.list[n*v.list_pitch+pos]=i;
    }
}
template<int N,int Tail,bool Tiny,int Unroll=1>
inline void predict(cudaStream_t s,const Full& h,const float* x,int* bytes){
    auto v=h.v;
    vf::aq<<<8*N,256,0,s>>>(x,v.qx,N*64);
    vfhead::detail::project<true,false,4,true><<<N,256,0,s>>>(v,true);
    if constexpr(Tail>0&&N<=8)one_query<<<Tail,K/8,0,s>>>(v.qz,bytes);
    if constexpr(Tail>0&&N>8)vfside::pack_signed<<<Tail,K/8,0,s>>>(v.qz,bytes);
    project<N,Tail,Tiny,Unroll><<<v.rows/128,128,0,s>>>(v,bytes);
    if constexpr(Tiny)stage<<<dim3(blocks,N),256,0,s>>>(v);
    else vfnativehead::ops::stage<<<dim3(blocks,N),256,0,s>>>(v);
    vfnativehead::ops::choose<<<N,32,0,s>>>(v);
    if(h.expanded)vfhead::detail::anchor<true><<<N,32,0,s>>>(v);
    else vfhead::detail::anchor<false><<<N,32,0,s>>>(v);
}
template<int N,bool Tiny>
inline void verify(cudaStream_t s,const Full& h,const float* peer=nullptr) {
    if constexpr(!Tiny)h.verify(s,N,peer);
    else {
        auto v=h.v;
        filter<<<dim3(v.rows/256,N),256,0,s>>>(v,peer);
        if(h.expanded)vfhead::detail::rerank<true><<<dim3(blocks,N),256,0,s>>>(v);
        else vfhead::detail::rerank<false><<<dim3(blocks,N),256,0,s>>>(v);
        vfnativehead::ops::finish<<<N,32,0,s>>>(v,h.first,h.output);
    }
}
} // namespace edge
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

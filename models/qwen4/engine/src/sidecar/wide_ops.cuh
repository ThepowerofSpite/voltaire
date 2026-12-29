#pragma once
#include "edge.cuh"
namespace edge::wide {
template<int N,int Tail,bool Tiny,int Unroll>
static __global__ __launch_bounds__(128) void project(View v,const int* bytes){
    constexpr int H=(N-Tail+7)/8;
    static_assert(N>=17&&N<=32);
    static_assert(Tail==0||(Tail>=1&&Tail<=8&&(N-Tail)%8==0));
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
template<int N,int Tail>
inline void fit(cudaStream_t s,const View& v){
    if constexpr(Tail){
        constexpr int skip=N-Tail-8;
        vfside::pack_signed<<<Tail,K/8,0,s>>>(v.qz+skip*(K/2),v.list);
    }
    edge::wide::project<N,Tail,true,1><<<v.rows/128,128,0,s>>>(v,v.list);
}
} // namespace edge::wide
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

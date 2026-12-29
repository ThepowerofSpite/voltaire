#pragma once
#include "share64_ops.cuh"
namespace edge::keys {
using share64::order;
template<int N,int Mode>
static __global__ __launch_bounds__(128) void project(View v,const int* bytes){
    // 1 = compact HMMA. 2 = byte tail. 3 = compact 24-wide panels.
    constexpr int Tail=Mode==2?(N<=8?N:N%8):0;
    constexpr int H=N==28?2:(N-Tail+7)/8;
    constexpr int Unroll=N<=8?2:1;
    static_assert((Mode==3&&N>=40&&N<=64&&N%8==0)
       ||(Mode==2&&(N==1||N==4||N==8||N==12||N==20))
       ||(Mode==1&&(N==8||N==12||N==20||N==24||N==28)));
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    if constexpr(Mode==3){
        constexpr int P=(N+23)/24,T=(N-24*(P-1))/8;
        int p=blockIdx.x%P,tile=(blockIdx.x/P)*4+warp;
        if constexpr(T!=3)if(p==P-1){
            share64::tile_loop<T,true>(v,tile,(P-1)*24);
            return;
        }
        share64::tile_loop<3,true>(v,tile,p*24);
    }else{
    constexpr int P=N==28?2:1;
    int n0=(blockIdx.x%P)*16;
    int tile=(blockIdx.x/P)*4+warp,tid=tile*32+lane;
    int idx=(lane&3)+4*(lane>>4);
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
                    int ix=n0+t*8+idx<N?idx:0;
                    uint4 a=__ldg(reinterpret_cast<const uint4*>(v.qz)+(n0/8+t)*K+g*32+j*8+ix);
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
    if constexpr(H){
    U best[H][2]={};
    #pragma unroll
    for(int pair=0;pair<2;++pair){
        int x=tile*32+((lane&15)>>2)*8+(lane&2)+4*pair;
        Meta a=meta(v.row,x),b=meta(v.row,x+1);
        #pragma unroll
        for(int t=0;t<H;++t){
            #pragma unroll
            for(int j=0;j<4;j+=2){
                int n=n0+t*8+(lane&1)+4*(lane>>4)+j;
                if(n>=N)continue;
                Meta r=meta(v.in,n);
                float2 e=vfside::score_radius(a,r,c[t][pair*4+j]),f=vfside::score_radius(b,r,c[t][pair*4+j+1]);
                {
                    U z=pack(e),y=pack(f);
                    reinterpret_cast<U*>(v.score)[(n*v.rows+x)/2]=(z>>16)|(y&0xffff0000u);
                    U q=max(order(z,x&31),order(y,(x&31)+1));
                    best[t][j/2]=pair?max(best[t][j/2],q):q;
                }
            }
        }
    }
    {
        #pragma unroll
        for(int t=0;t<H;++t){
            #pragma unroll
            for(int j=0;j<4;j+=2){
                U y=best[t][j/2];
                #pragma unroll
                for(int d=2;d<=8;d*=2)y=max(y,__shfl_xor_sync(0xffffffffu,y,d));
                int n=n0+t*8+(lane&1)+4*(lane>>4)+j;
                if(n<N&&(lane&14)==0)reinterpret_cast<U*>(v.radius)[n*(v.rows/32)+tile]=y;
            }
        }
    }
    }
    if constexpr(Tail){
        int x=sidecar::local(tid);
        auto a=meta(v.row,x);
        #pragma unroll
        for(int r=0;r<Tail;++r){
            int n=N-Tail+r;
            auto m=meta(v.in,n);
            U z=pack(vfside::score_radius(a,m,float(d[r])+16.f*m.aux));
            reinterpret_cast<share64::Hword*>(v.score)[n*v.rows+x]=static_cast<share64::Hword>(z>>16);
            U best=order(z,x&31);
            #pragma unroll
            for(int delta=16;delta;delta/=2)
                best=max(best,__shfl_down_sync(0xffffffffu,best,delta));
            if(!lane)reinterpret_cast<U*>(v.radius)[n*(v.rows/32)+tile]=best;
        }
    }
    }
}
template<int N,int Mode>
inline void launch(cudaStream_t s,const View& v){
    if constexpr(Mode==2&&N<=8)one_query<<<N,K/8,0,s>>>(v.qz,v.list);
    if constexpr(Mode==2&&N>8)vfside::pack_signed<<<N%8,K/8,0,s>>>(v.qz+(N-N%8-8)*(K/2),v.list);
    constexpr int P=Mode==3?(N+23)/24:N==28?2:1;
    project<N,Mode><<<(v.rows/128)*P,128,0,s>>>(v,v.list);
}
} // namespace edge::keys
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

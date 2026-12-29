#pragma once
#include "edge.cuh"
namespace edge::share {
template<int N,int Shape>
static __global__ __launch_bounds__(128) void project(View v) {
    constexpr int Chunk=Shape/10,Mode=Shape%10;
    constexpr int P=(N+Chunk-1)/Chunk,H=Chunk/8;
    static_assert(Chunk==8||Chunk==16);
    static_assert(N<=32&&P>1&&N-(P-1)*Chunk>Chunk-8);
    int warp=threadIdx.x>>5,lane=threadIdx.x&31,tile=0,p=0;
    if constexpr(Mode==0){
        int w=blockIdx.x*4+warp;p=w%P;tile=w/P;
    } else if constexpr(Mode==1){
        p=blockIdx.x%P;tile=(blockIdx.x/P)*4+warp;
    } else {
        unsigned rows=v.rows/128;
        p=blockIdx.x/rows;tile=(blockIdx.x%rows)*4+warp;
    }
    int n0=p*Chunk;
    int idx=(lane&3)+4*(lane>>4);
    float c[H][8]={};
    #pragma unroll 1
    for(int g=0;g<K/32;++g){
        uint4 a=__ldg(reinterpret_cast<const uint4*>(v.code)+(tile*(K/32)+g)*32+lane);
        U w[4]={a.x,a.y,a.z,a.w};
        #pragma unroll
        for(int i=0;i<4;++i){
            uint2 lo=make_uint2(sidecar::pair(w[i],0),sidecar::pair(w[i],4));
            uint2 hi=make_uint2(sidecar::pair(w[i],8),sidecar::pair(w[i],12));
            #pragma unroll
            for(int t=0;t<H;++t){
                int ix=N%8==0||n0+t*8+idx<N?idx:0;
                auto z=__ldg(reinterpret_cast<const uint4*>(v.qz)+(p*H+t)*K+g*32+i*8+ix);
                sidecar::mma(c[t],make_uint2(z.x,z.y),lo);
                sidecar::mma(c[t],make_uint2(z.z,z.w),hi);
            }
        }
    }
    #pragma unroll
    for(int pair=0;pair<2;++pair){
        int x=tile*32+((lane&15)>>2)*8+(lane&2)+4*pair;
        Meta a=meta(v.row,x),b=meta(v.row,x+1);
        #pragma unroll
        for(int t=0;t<H;++t){
            #pragma unroll
            for(int j=0;j<4;j+=2){
                int n=n0+t*8+(lane&1)+4*(lane>>4)+j;
                if(N%8!=0&&n>=N)continue;
                Meta r=meta(v.in,n);
                store2<true>(v,n,x,vfside::score_radius(a,r,c[t][pair*4+j]),vfside::score_radius(b,r,c[t][pair*4+j+1]));
            }
        }
    }
}
template<int N,int Shape>
inline void run_project(cudaStream_t s,const View& v){
    constexpr int Chunk=Shape/10,P=(N+Chunk-1)/Chunk;
    edge::share::project<N,Shape><<<(v.rows/128)*P,128,0,s>>>(v);
}
} // namespace edge::share
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

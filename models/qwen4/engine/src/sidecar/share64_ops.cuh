#pragma once
#include "edge.cuh"
// Aligned 8-query panels. Shapes 80,161,241 keep the usual score words.
// 163 stores only upward rounded bounds and tie-stable per-warp argmax keys.
namespace edge::share64 {
using Hword=unsigned short;
// Reorder the non-NaN binary16 line as unsigned integers. Both zeros have
// one key. The low bits favor the first of 32 adjacent vocabulary rows.
static __device__ __forceinline__ U order(U h,U i){
    h&=65535u;
    h=(h&32767u)?h:0;
    return ((h^((h&32768u)?65535u:32768u))<<16)|(31u-i);
}
static __device__ __forceinline__ float inverse(U key){
    U h=key>>16;
    return __half2float(__ushort_as_half(Hword(h^((h&32768u)?32768u:65535u))));
}
template<int H,bool Compact>
static __device__ __forceinline__ void tile_loop(View v,int tile,int n0){
    const int lane=threadIdx.x&31;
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
                auto z=__ldg(reinterpret_cast<const uint4*>(v.qz)+(n0/8+t)*K+g*32+i*8+idx);
                sidecar::mma(c[t],make_uint2(z.x,z.y),lo);
                sidecar::mma(c[t],make_uint2(z.z,z.w),hi);
            }
        }
    }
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
                Meta r=meta(v.in,n);
                float2 e=vfside::score_radius(a,r,c[t][pair*4+j]),f=vfside::score_radius(b,r,c[t][pair*4+j+1]);
                if constexpr(Compact){
                    U z=pack(e),y=pack(f);
                    reinterpret_cast<U*>(v.score)[(n*v.rows+x)/2]=(z>>16)|(y&0xffff0000u);
                    U q=max(order(z,x&31),order(y,(x&31)+1));
                    best[t][j/2]=pair?max(best[t][j/2],q):q;
                }else store2<true>(v,n,x,e,f);
            }
        }
    }
    if constexpr(Compact){
        #pragma unroll
        for(int t=0;t<H;++t){
            #pragma unroll
            for(int j=0;j<4;j+=2){
                U y=best[t][j/2];
                #pragma unroll
                for(int d=2;d<=8;d*=2)y=max(y,__shfl_xor_sync(0xffffffffu,y,d));
                int n=n0+t*8+(lane&1)+4*(lane>>4)+j;
                if((lane&14)==0)reinterpret_cast<U*>(v.radius)[n*(v.rows/32)+tile]=y;
            }
        }
    }
}
template<int N,int Shape>
static __global__ __launch_bounds__(128) void project(View v){
    constexpr int C=Shape/10,M=Shape%10,P=(N+C-1)/C,L=N-(P-1)*C;
    static_assert(Shape==80||Shape==161||Shape==241||Shape==163);
    static_assert(N>=16&&N<=64&&N%8==0);
    int warp=threadIdx.x>>5,tile,p;
    if constexpr(M==0){
        int w=blockIdx.x*4+warp;
        p=w%P;tile=w/P;
    }else{
        p=blockIdx.x%P;tile=(blockIdx.x/P)*4+warp;
    }
    if constexpr(L!=C){
        if(p==P-1){tile_loop<L/8,M==3>(v,tile,(P-1)*C);return;}
    }
    tile_loop<C/8,M==3>(v,tile,p*C);
}
template<int N,int Shape>
inline void launch(cudaStream_t s,View v){
    constexpr int C=Shape/10,P=(N+C-1)/C;
    project<N,Shape><<<(v.rows/128)*P,128,0,s>>>(v);
}
// 128 independent warp reductions over the compact 32-way winners.
static __global__ void reduce(View v){
    int n=blockIdx.y,r=blockIdx.x,l=threadIdx.x,m=v.rows/32;
    float val=-CUDART_INF_F;int id=V;
    for(int i=r*32+l;i<m;i+=blocks*32){
        U z=reinterpret_cast<U*>(v.radius)[n*m+i];
        int k=i*32+31-int(z&31u);
        float a=inverse(z);
        if(a>val||(a==val&&k<id)){val=a;id=k;}
    }
    vf::max_pair(val,id);
    if(!l){v.index[n*blocks+r]=id;v.value[n*blocks+r]=val;}
}
static __global__ void keep(View v,const float* peer){
    int n=blockIdx.y,i=blockIdx.x*256+threadIdx.x,lane=threadIdx.x&31;
    float u=__half2float(reinterpret_cast<const half*>(v.score)[n*v.rows+i]);
    float pivot=v.lower[n];
    if(peer)pivot=fmaxf(pivot,peer[n]);
    bool take=i==v.pivot[n]||!(u<pivot);
    U mask=__ballot_sync(0xffffffffu,take);
    if(mask){
        int base=0;
        if(!lane)base=atomicAdd(v.count+n,__popc(mask));
        int pos=__shfl_sync(0xffffffffu,base,0)+__popc(mask&((1u<<lane)-1));
        if(take&&pos<v.list_pitch)v.list[n*v.list_pitch+pos]=i;
    }
}
} // namespace edge::share64
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// A row owner accumulates low terms in their original order after a shared
// transpose. For the upper projection, every XOR stages two token sums onto
// complementary lanes before a single gate evaluation. Preserve all FMA sites.
#include "fast.cuh"
namespace vfhc {
namespace transposed {
using vf::QuantRow;
using vf::Byte;
struct Packet {float d;int2 q;};
static __device__ __forceinline__ Packet ordinary(const Byte* w,int panel,int lane){
    auto* p=w+panel*272+(lane>>2)*34;
    int offset=2+(lane&3)*8;
    return {vf::halfat(p),make_int2(int(vf::read4(p+offset)),int(vf::read4(p+offset+4)))};
}
template<bool Packed,int Count>
static __device__ __forceinline__ Packet get(const Byte* w,int panel,int lane){
    if constexpr(!Packed)return ordinary(w,panel,lane);
    auto* p=w+256*Count+16*panel+2*(lane>>2);
    return {vf::halfat(p),reinterpret_cast<const int2*>(w)[panel*32+lane]};
}
static __global__ void relayout(int count,const Byte* src,Byte* dst){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,panel=tid/32,lane=tid&31;
    if(panel>=count)return;
    reinterpret_cast<int2*>(dst)[tid]=ordinary(src,panel,lane).q;
    if(!(lane&3)){
        auto* d=reinterpret_cast<unsigned short*>(dst+256*count);
        d[8*panel+(lane>>2)]=*reinterpret_cast<const unsigned short*>(src+272*panel+34*(lane>>2));
    }
}
static __device__ __forceinline__ int dot(Packet p,const QuantRow& a,int lane){
    int b=(lane&3)*2;
    return __dp4a(p.q.y,a.q[b+1],__dp4a(p.q.x,a.q[b],0));
}
template<bool Packed,int Tile,int Warps=8>
static __global__ void lower(int N,const QuantRow* q,const Byte* weight,float* lo){
    static_assert(32%Warps==0);
    constexpr int ph=(Tile+Warps-1)/Warps;
    __shared__ float coeff[Tile][Warps][32];
    __shared__ int dots[Tile][Warps][32];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,r=blockIdx.x,n0=blockIdx.y*Tile;
    float sum[ph]={};
    #pragma unroll
    for(int base=0;base<32;base+=Warps){
        int panel=base+warp;
        Packet p=get<Packed,260*32>(weight,r*32+panel,lane);
        #pragma unroll
        for(int t=0;t<Tile;++t){
            if(n0+t<N){
                auto& a=q[(n0+t)*256+panel*8+(lane>>2)];
                coeff[t][warp][lane]=p.d*a.d;
                dots[t][warp][lane]=dot(p,a,lane);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int phase=0;phase<ph;++phase){
            int t=warp+phase*Warps;
            if(t<Tile&&n0+t<N){
                #pragma unroll
                for(int k=0;k<Warps;++k)
                    sum[phase]=fmaf(coeff[t][k][lane],float(dots[t][k][lane]),sum[phase]);
            }
        }
        if(base+Warps<32)__syncthreads();
    }
    #pragma unroll
    for(int phase=0;phase<ph;++phase){
        int t=warp+phase*Warps;
        if(t<Tile&&n0+t<N){
            float out=vf::warpSum(sum[phase]);
            if(!lane)lo[(n0+t)*260+r]=out;
        }
    }
}
// At each stage each lane keeps the term for the token owned by its
// address bit, and sends the other term to the lane with that bit flipped.
template<int T,int Bit=16>
static __device__ __forceinline__ float fold(const float (&a)[T]){
    if constexpr(T==1){
        float v=a[0];
        #pragma unroll
        for(int k=Bit;k;k>>=1)v+=__shfl_xor_sync(0xffffffffu,v,k);
        return v;
    } else {
        bool odd=threadIdx.x&Bit;
        float y[T/2];
        #pragma unroll
        for(int j=0;j<T/2;++j){
            float left=a[2*j],right=a[2*j+1];
            y[j]=(odd?right:left)+__shfl_xor_sync(0xffffffffu,odd?left:right,Bit);
        }
        return fold<T/2,Bit/2>(y);
    }
}
template<bool Packed,int Tile,bool Fold>
static __global__ void upper(int N,const QuantRow* h,const Byte* weight,const float* z,float* mixed){
    __shared__ float gates[4][Tile];
    int j=blockIdx.x,lane=threadIdx.x&31,r=threadIdx.x>>5,n0=blockIdx.y*Tile;
    Packet p=get<Packed,8192>(weight,j+2048*r,lane);
    float scores[Tile]={};
    #pragma unroll
    for(int t=0;t<Tile;++t){
        if(n0+t<N){
            auto& a=h[(n0+t)*8+(lane>>2)];
            scores[t]=(p.d*a.d)*float(dot(p,a,lane));
        }
    }
    if constexpr(Fold){
        float s=fold<Tile>(scores);
        if(!(lane&((32/Tile)-1))){
            int t=(__brev(unsigned(lane))>>27)&(Tile-1);
            gates[r][t]=detail::sigmoid(s);
        }
    } else {
        float v=0.f;
        #pragma unroll
        for(int t=0;t<Tile;++t){
            float s=vf::warpSum(scores[t]);
            if(lane==t)v=s;
        }
        if(lane<Tile)gates[r][lane]=detail::sigmoid(v);
    }
    __syncthreads();
    if(threadIdx.x<Tile&&n0+int(threadIdx.x)<N){
        int t=threadIdx.x,n=n0+t;
        float result=0.f;
        #pragma unroll
        for(int k=0;k<4;++k)result=fmaf(z[n*8192+k*2048+j],gates[k][t],result);
        mixed[n*2048+j]=.25f*result;
    }
}
template<bool Packed,int Tile,int Warps=8>
static inline void low_launch(cudaStream_t s,int N,const QuantRow* q,const Byte* d,float* lo){
    lower<Packed,Tile,Warps><<<dim3(260,(N+Tile-1)/Tile),32*Warps,0,s>>>(N,q,d,lo);
}
template<bool Packed,int Tile>
static inline void high_launch(cudaStream_t s,int N,const QuantRow* h,const Byte* w,const float* z,float* out,bool fused){
    dim3 grid(2048,(N+Tile-1)/Tile);
    if(fused)upper<Packed,Tile,true><<<grid,128,0,s>>>(N,h,w,z,out);
    else upper<Packed,Tile,false><<<grid,128,0,s>>>(N,h,w,z,out);
}
template<bool Packed>
static inline void run(cudaStream_t s,int N,HC w,const float* in,float* out,float* coeff,
                       float* scratch,int lmode,int umode){
    auto* d=static_cast<const Byte*>(w.down);
    auto* u=static_cast<const Byte*>(w.up);
    auto* z=scratch;
    auto* lo=scratch+16384*N;
    auto* q=reinterpret_cast<QuantRow*>(scratch+8192*N);
    auto* h=reinterpret_cast<QuantRow*>(lo+260*N);
    accelerated::start<<<4*N,512,0,s>>>(in,w.norm,z,q);
    if(lmode==0&&!Packed){
        if(N==1)accelerated::panel_low<1,true><<<260,256,0,s>>>(N,q,d,lo);
        else accelerated::panel_low<2,true><<<dim3(260,(N+1)/2),256,0,s>>>(N,q,d,lo);
    } else if(lmode==1)low_launch<Packed,4,4>(s,N,q,d,lo);
    else if(lmode==2)low_launch<Packed,4>(s,N,q,d,lo);
    else if(lmode==3)low_launch<Packed,8>(s,N,q,d,lo);
    else if(lmode==4)low_launch<Packed,16>(s,N,q,d,lo);
    else if(lmode==5)low_launch<Packed,2>(s,N,q,d,lo);
    else low_launch<Packed,8,16>(s,N,q,d,lo);
    accelerated::intermediate<<<N,64,0,s>>>(lo,h,coeff);
    if(umode==0&&!Packed){
        if(N==1)accelerated::four_warp<1><<<2048,128,0,s>>>(N,h,u,z,out);
        else if(N==2)accelerated::four_warp<2><<<2048,128,0,s>>>(N,h,u,z,out);
        else accelerated::four_warp<4><<<dim3(2048,(N+3)/4),128,0,s>>>(N,h,u,z,out);
    } else if(umode<=2)high_launch<Packed,4>(s,N,h,u,z,out,umode==2);
    else if(umode<=4)high_launch<Packed,8>(s,N,h,u,z,out,umode==4);
    else high_launch<Packed,16>(s,N,h,u,z,out,umode==6);
}
} // transposed
// Raw GGUF layout. Every path uses the same workspace and one-warp
// summation target as fast_mix(2,1). Preserve the non-Q8 and head fallback.
inline void transpose_mix(cudaStream_t s,int N,HC w,const float* in,float* out,float* coeff,float* scratch){
    if(!coeff||w.down_type!=8||w.up_type!=8||N<=2)
        return fast_mix(s,N,w,in,out,coeff,scratch,2,1);
    int lo=N<=4?5:(N<=8?2:1),hi=N<=4?2:4;
    transposed::run<false>(s,N,w,in,out,coeff,scratch,lo,hi);
}
} // vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

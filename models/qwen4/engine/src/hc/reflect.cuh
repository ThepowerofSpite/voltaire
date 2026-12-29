#pragma once
// Isolate arithmetic drift against a striped reduction. No reference runtime.
#include "fast.cuh"
namespace vfhc {
namespace striped {
template<int Parts,int Tile,bool Fused>
static __global__ void project(int N,const vf::QuantRow* q,const vf::Byte* weight,float* lo){
    int lane=threadIdx.x&31,part=threadIdx.x/32,row=blockIdx.x,start=blockIdx.y*Tile;
    int b=(lane&3)*2,g=lane>>2;
    __shared__ float partial[Parts][Tile][32];
    float sum[Tile]={};
    #pragma unroll
    for(int j=0;j<32;j+=Parts){
        int z=j+part;
        const auto* p=weight+(row*32+z)*272+g*34;
        int a=int(vf::read4(p+2+b*4)),d=int(vf::read4(p+6+b*4));
        float scale=vf::halfat(p);
        #pragma unroll
        for(int t=0;t<Tile;++t){
            int n=start+t;
            if(n<N){
                const auto& v=q[n*256+z*8+g];
                float y=float(__dp4a(d,v.q[b+1],__dp4a(a,v.q[b],0)));
                if constexpr(Fused)sum[t]=fmaf(scale*v.d,y,sum[t]);
                else sum[t]=__fadd_rn(sum[t],__fmul_rn(scale*v.d,y));
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;++t)partial[part][t][lane]=sum[t];
    __syncthreads();
    // Each output gets its own warp. Merge stripes in increasing order
    // before the conventional XOR tree. XOR pairs are 16,8,4,2,1.
    #pragma unroll
    for(int offset=0;offset<Tile;offset+=Parts){
        int t=offset+part;
        if(t<Tile&&start+t<N){
            float v=partial[0][t][lane];
            #pragma unroll
            for(int i=1;i<Parts;++i)v+=partial[i][t][lane];
            v=vf::warpSum(v);
            if(!lane)lo[(start+t)*260+row]=v;
        }
    }
}
template<int Parts,int Tile>
static inline void launch(cudaStream_t s,int n,const vf::QuantRow* q,const vf::Byte* d,float* lo,bool fma){
    dim3 grid(260,(n+Tile-1)/Tile);
    if(fma)project<Parts,Tile,true><<<grid,32*Parts,0,s>>>(n,q,d,lo);
    else project<Parts,Tile,false><<<grid,32*Parts,0,s>>>(n,q,d,lo);
}
}
inline void reflect(cudaStream_t s,int N,HC w,const float* in,float* out,float* coeff,float* scratch,
                    bool fma=true,int parts=0){
    if(!coeff||w.down_type!=8||w.up_type!=8)return mix(s,N,w,in,out,coeff,scratch);
    const auto* d=static_cast<const vf::Byte*>(w.down);
    const auto* u=static_cast<const vf::Byte*>(w.up);
    auto* q=reinterpret_cast<vf::QuantRow*>(scratch+8192*N);
    auto* lo=scratch+16384*N;
    auto* h=reinterpret_cast<vf::QuantRow*>(lo+260*N);
    if(!parts)parts=N<=4?4:(N<=8?2:1);
    accelerated::start<<<4*N,512,0,s>>>(in,w.norm,scratch,q);
    if(parts==4){
        if(N==1)striped::launch<4,1>(s,N,q,d,lo,fma);
        else if(N==2)striped::launch<4,2>(s,N,q,d,lo,fma);
        else striped::launch<4,4>(s,N,q,d,lo,fma);
    } else if(parts==2)striped::launch<2,4>(s,N,q,d,lo,fma);
    else if(fma)accelerated::panel_low<2,true><<<dim3(260,(N+1)/2),256,0,s>>>(N,q,d,lo);
    else accelerated::panel_low<2,false><<<dim3(260,(N+1)/2),256,0,s>>>(N,q,d,lo);
    accelerated::intermediate<<<N,64,0,s>>>(lo,h,coeff);
    if(N==1)accelerated::four_warp<1><<<2048,128,0,s>>>(N,h,u,scratch,out);
    else if(N==2)accelerated::four_warp<2><<<2048,128,0,s>>>(N,h,u,scratch,out);
    else accelerated::four_warp<4><<<dim3(2048,(N+3)/4),128,0,s>>>(N,h,u,scratch,out);
}
} // namespace vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

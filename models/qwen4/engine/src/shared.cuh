#pragma once
#include "expand.cuh"
namespace vf { namespace shared {
// Both projections consume exactly the same q8 activation. Each warp owns
// one pair of rows. Keep FP32 reduction order fixed. Mode 2 probes the fast
// SFU exponential. Mode 3 rerounds one projection through FP64 FMA.
template<int Tile,int Mode,int Warps>
static __global__ __launch_bounds__(Warps*32)
void pair_rows(int n,const int4* __restrict__ x,const float2* __restrict__ xs,
               const int4* __restrict__ g,const int4* __restrict__ u,float* __restrict__ out){
    constexpr int R=512,K=2048,L=K/16;
    int r=blockIdx.x*Warps+(threadIdx.x>>5),lane=threadIdx.x&31,t0=blockIdx.y*Tile;
    const float* gs=(const float*)(g+R*L);
    const float* us=(const float*)(u+R*L);
    float gate[Tile]={},up[Tile]={};
    #pragma unroll
    for(int k=lane;k<L;k+=32){
        int a=r*L+k;
        int4 wg=g[a],wu=u[a];float dg=gs[a>>1],du=us[a>>1];
        #pragma unroll
        for(int j=0;j<Tile;j++)if(t0+j<n){
            int m=(t0+j)*L+k;int4 xi=x[m];float d=xs[m>>1].x;
            int pg=expand::dot(wg,xi),pu=expand::dot(wu,xi);
            gate[j]=fmaf(dg*d,float(pg),gate[j]);
            if constexpr(Mode==3)up[j]=float(__fma_rn(double(du*d),double(pu),double(up[j])));
            else up[j]=fmaf(du*d,float(pu),up[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<Tile;j++){
        float a=warpSum(gate[j]),b=warpSum(up[j]);
        if(lane==0&&t0+j<n){
            float f=Mode==2?1.f/(1.f+__expf(-a)):sigmoid(a);
            out[(t0+j)*R+r]=(a*f)*b;
        }
    }
}
template<int Mode,int Warps=4>
inline void pair_tiles(cudaStream_t s,int n,const Byte* x,const Weight& g,const Weight& u,float* y,int tile){
#define VF_DUAL_TILE(t) pair_rows<t,Mode,Warps><<<dim3(512/Warps,(n+t-1)/t),Warps*32,0,s>>>(n,(const int4*)x,(const float2*)(x+n*2048),(const int4*)g.dev,(const int4*)u.dev,y)
    if(n==1){VF_DUAL_TILE(1);}
    else if(n==2){VF_DUAL_TILE(2);}
    else if(n<=4||tile==4){VF_DUAL_TILE(4);}
    else{VF_DUAL_TILE(8);}
#undef VF_DUAL_TILE
}
inline bool apply(cudaStream_t s,int n,const float* src,const Weight& g,const Weight& u,float* dst,int mode,int tile){
    if(mode==0||g.type!=expand::tag+8||u.type!=expand::tag+8)return false;
    require(g.k==2048&&g.m==512&&u.k==2048&&u.m==512&&size_t(n)*2560<=tmpcount*sizeof(QuantRow),"shared matmul");
    auto* x=(Byte*)tmpq;
    expand::make_x<<<n*8,256,0,s>>>(src,x,(float2*)(x+n*2048),n*2048);
    switch(mode){
        case 1:pair_tiles<1>(s,n,x,g,u,dst,tile);break;
        case 2:pair_tiles<2>(s,n,x,g,u,dst,tile);break;
        case 3:pair_tiles<3>(s,n,x,g,u,dst,tile);break;
        case 4:pair_tiles<1,1>(s,n,x,g,u,dst,tile);break;
        case 5:pair_tiles<1,2>(s,n,x,g,u,dst,tile);break;
        default:throw std::runtime_error("bad shared mode");
    }
    return true;
}
} } // vf::shared
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

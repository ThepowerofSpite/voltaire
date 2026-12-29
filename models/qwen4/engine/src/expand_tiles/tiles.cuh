#pragma once
// K=2048 only. Include in the same TU as native/expand.cuh.
// Inputs and scale metadata are already packed by the stock make_x and stage.
#include "../expand.cuh"
namespace vf { namespace expand_tiles {
constexpr int K=2048;
constexpr int vectors=K/16;
constexpr int last_mode=9;
template<int Kind,int Warps,int Rows,bool Shared,int Tile=8,bool Interleave=false,bool Push=false>
static __global__ __launch_bounds__(32*Warps) void product(
        int N,int M,const int4* __restrict__ x,const float2* __restrict__ xm,
        const int4* __restrict__ w,const float* __restrict__ wm,float* __restrict__ y,
        float* __restrict__ peer=nullptr) {
    static_assert(Kind>=0&&Kind<=2&&Warps>0&&Rows>0&&Tile>0);
    constexpr int threads=32*Warps;
    constexpr int length=vectors*Tile;
    __shared__ int4 sx[Shared?length:1];
    __shared__ float2 sm[Shared?length/2:1];
    const int tid=threadIdx.x,lane=tid&31;
    const int t0=int(Interleave?blockIdx.x:blockIdx.y)*Tile;
    const int r0=(int(Interleave?blockIdx.y:blockIdx.x)*Warps+(tid>>5))*Rows;
    if constexpr(Shared){
        const int available=(N-t0)*vectors;
        // Every thread, including inactive output rows, fills its part of
        // both arrays. Each 16-byte vector is written once. The last tile
        // receives zeroes in unused rows so all shared reads are defined.
#pragma unroll
        for(int i=tid;i<length;i+=threads)
            sx[i]=i<available?x[t0*vectors+i]:make_int4(0,0,0,0);
#pragma unroll
        for(int i=tid;i<length/2;i+=threads)
            sm[i]=i<available/2?xm[t0*(vectors/2)+i]:make_float2(0.f,0.f);
        __syncthreads();
    }
    if(r0>=M)return;
    float acc[Rows][Tile]={};
#pragma unroll 2
    for(int k=lane;k<vectors;k+=32){
        int4 weight[Rows];
        float d[Rows],bias[Rows];
#pragma unroll
        for(int h=0;h<Rows;++h){
            // An incomplete final warp repeats its first valid row for
            // unused register slots. The epilogue never writes them.
            int row=(Rows==1||r0+h<M)?r0+h:r0;
            int ii=row*vectors+k;
            weight[h]=w[ii];
            if constexpr(Kind==2){
                float2 z=reinterpret_cast<const float2*>(wm)[ii/2];
                d[h]=z.x;bias[h]=(lane&1)?0.f:z.y;
            }else d[h]=wm[Kind==1?ii:ii/2];
        }
#pragma unroll
        for(int j=0;j<Tile;++j){
            int4 a;
            float2 m;
            if constexpr(Shared){
                const int at=j*vectors+k;
                a=sx[at];m=sm[at/2];
            }else{
                if(t0+j>=N)continue;
                const int at=(t0+j)*vectors+k;
                a=x[at];m=xm[at/2];
            }
#pragma unroll
            for(int h=0;h<Rows;++h){
                int p=expand::dot(weight[h],a);
                float f=d[h]*m.x;
                acc[h][j]=fmaf(f,float(p),acc[h][j]);
                if constexpr(Kind==2)acc[h][j]=fmaf(bias[h],m.y,acc[h][j]);
            }
        }
    }
#pragma unroll
    for(int h=0;h<Rows;++h){
#pragma unroll
        for(int j=0;j<Tile;++j){
            float sum=warpSum(acc[h][j]);
            if(!lane&&t0+j<N&&r0+h<M){
                int idx=(t0+j)*M+r0+h;
                y[idx]=sum;
                if constexpr(Push)peer[idx]=sum;
            }
        }
    }
}
template<int Warps,int Rows,bool Shared,int Tile=8,bool Interleave=false>
inline void call(cudaStream_t s,int N,int M,int t,const Byte* w,const Byte* x,float* y,float* peer=nullptr){
    int gm=(M+Warps*Rows-1)/(Warps*Rows),gn=(N+Tile-1)/Tile;
    dim3 grid(Interleave?gn:gm,Interleave?gm:gn);
    require(grid.y<=65535u,"expand grid height");
#define VF_EXPTILE(q) do{ if(peer) product<q,Warps,Rows,Shared,Tile,Interleave,true><<<grid,Warps*32,0,s>>>(N,M, \
    reinterpret_cast<const int4*>(x),reinterpret_cast<const float2*>(x+size_t(N)*K), \
    reinterpret_cast<const int4*>(w),reinterpret_cast<const float*>(w+size_t(M)*K),y,peer); \
    else product<q,Warps,Rows,Shared,Tile,Interleave,false><<<grid,Warps*32,0,s>>>(N,M, \
    reinterpret_cast<const int4*>(x),reinterpret_cast<const float2*>(x+size_t(N)*K), \
    reinterpret_cast<const int4*>(w),reinterpret_cast<const float*>(w+size_t(M)*K),y,nullptr); }while(0)
    if(expand::affine(t))VF_EXPTILE(2);
    else if(t==14)VF_EXPTILE(1);
    else VF_EXPTILE(0);
#undef VF_EXPTILE
}
inline void run(cudaStream_t s,int N,int M,int t,const Byte* w,const Byte* x,float* y,int mode){
    require(N>0&&M>0&&expand::packed(t)&&N<=INT_MAX/K&&M<=INT_MAX/K&&N<=INT_MAX/M,"expand tile shape");
    switch(mode){
        case 0:expand::run<K>(s,N,M,t,w,x,y,8);return;
        case 1:call<4,1,true>(s,N,M,t,w,x,y);return;
        case 2:call<8,1,true>(s,N,M,t,w,x,y);return;
        case 3:call<4,2,false>(s,N,M,t,w,x,y);return;
        case 4:call<8,1,false>(s,N,M,t,w,x,y);return;
        case 5:call<16,1,true>(s,N,M,t,w,x,y);return;
        case 6:call<8,2,true>(s,N,M,t,w,x,y);return;
        case 7:call<8,1,true,14>(s,N,M,t,w,x,y);return;
        case 8:call<8,2,true,8,true>(s,N,M,t,w,x,y);return;
        case 9:call<8,1,true,8,true>(s,N,M,t,w,x,y);return;
        default:throw std::runtime_error("expand tile mode");
    }
}
} } // namespace vf::expand_tiles
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

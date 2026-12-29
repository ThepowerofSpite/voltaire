#pragma once
// Include after hc/mmstripe.cuh. No allocations, extra scratch or device reads on host.
// Each physical lane owns V of the original 256 independent FMA chains.
// V hypercube vertices are adjacent in the specified XOR addition order.
namespace vfhc { namespace mad {
template<bool BF>
static __device__ __forceinline__ float2 pair(const void* w,int k){
    if constexpr(BF){
        unsigned z=static_cast<const unsigned*>(w)[k];
        return make_float2(__uint_as_float(z<<16),__uint_as_float(z&0xffff0000u));
    }else return static_cast<const float2*>(w)[k];
}
template<int V>
static __device__ __forceinline__ float fold(float (&a)[V]){
    constexpr int L=32/V;
    #pragma unroll
    for(int d=V/2;d;d>>=1){
        #pragma unroll
        for(int v=0;v<d;++v)a[v]=__fadd_rn(a[v],a[v+d]);
    }
    float s=a[0];
    #pragma unroll
    for(int d=L/2;d;d>>=1)s=__fadd_rn(s,__shfl_xor_sync(0xffffffffu,s,d));
    // Original warpSum pads eight partials to 32. Keep both +0 terms
    // before the final three XORs, including negative-zero inputs.
    s=__fadd_rn(__fadd_rn(s,0.0f),0.0f);
    #pragma unroll
    for(int d=16;d>=L;d>>=1)s=__fadd_rn(s,__shfl_xor_sync(0xffffffffu,s,d));
    return s;
}
template<bool BF,int V,int R,int T,int Warps=4>
static __global__ __launch_bounds__(Warps*32)
void cube(int N,int M,const float2* __restrict__ x,const void* __restrict__ w,float* __restrict__ y){
    constexpr int W=8/V,L=32/V,Groups=Warps/W;
    static_assert((V==8||V==4||V==2)&&Warps%W==0);
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int group=warp/W,side=warp%W;
    int row=(blockIdx.x*Groups+group)*R,n0=blockIdx.y*T;
    if constexpr(W==1)if(row>=M)return;
    // Group count can exceed M only in the one-row specialization.
    if constexpr(W>1)row=row<M?row:0;
    int first=(lane&(L-1))+(lane/L)*(32*W)+32*side;
    int offset[T];
    #pragma unroll
    for(int t=0;t<T;++t)offset[t]=(n0+t<N?n0+t:N-1)*1024;
    float accum[R][T][V]={};
    #pragma unroll
    for(int k=0;k<4;++k){
        #pragma unroll
        for(int v=0;v<V;++v){
            int j=first+v*L+k*256;
            float2 b[R];
            #pragma unroll
            for(int r=0;r<R;++r)b[r]=pair<BF>(w,(row+r)*1024+j);
            #pragma unroll
            for(int t=0;t<T;++t){
                float2 a=x[offset[t]+j];
                #pragma unroll
                for(int r=0;r<R;++r){
                    float s=accum[r][t][v];
                    s=fmaf(b[r].x,a.x,s);
                    accum[r][t][v]=fmaf(b[r].y,a.y,s);
                }
            }
        }
    }
    // Low warp-ID bits are the last bits consumed by the original tree.
    __shared__ float pieces[Warps][R*T];
    #pragma unroll
    for(int r=0;r<R;++r){
        #pragma unroll
        for(int t=0;t<T;++t){
            float s=fold<V>(accum[r][t]);
            if constexpr(W==1){
                if(!lane&&n0+t<N)y[(n0+t)*M+row+r]=s;
            }else if(!lane)pieces[warp][t*R+r]=s;
        }
    }
    if constexpr(W>1){
        __syncthreads();
        if(side==0&&lane<R*T&&n0+lane/R<N&&(blockIdx.x*Groups+group)*R<M){
            float p[W];
            #pragma unroll
            for(int i=0;i<W;++i)p[i]=pieces[group*W+i][lane];
            #pragma unroll
            for(int d=W/2;d;d>>=1){
                #pragma unroll
                for(int i=0;i<d;++i)p[i]=__fadd_rn(p[i],p[i+d]);
            }
            y[(n0+lane/R)*M+row+lane%R]=p[0];
        }
    }
}
template<int V,int R,int T,int Warps=4>
static inline bool run(cudaStream_t s,int N,int M,const float* x,const void* w,int type,float* out){
    constexpr int width=R*Warps/(8/V);
    if((M%R)||R*T>32)return false;
    dim3 grid((M+width-1)/width,(N+T-1)/T);
    auto a=reinterpret_cast<const float2*>(x);
    if(type==0)cube<false,V,R,T,Warps><<<grid,32*Warps,0,s>>>(N,M,a,w,out);
    else cube<true,V,R,T,Warps><<<grid,32*Warps,0,s>>>(N,M,a,w,out);
    return true;
}
// Call only inside the existing plain dispatch, after all mask and
// prompt-arithmetic checks. Return false to retain the untouched path.
static inline bool launch(cudaStream_t s,int N,int K,int M,const float* x,const void* w,int type,float* out,int mode){
    if(K!=2048 || N<1 || N>64 || (type!=0&&type!=30) ||
       !(M==256||M==512||M==128||M==32||M==1))return false;
    if(M==1){
        // One CTA per token, no inter-row sharing, avoids mostly empty blocks.
        if(mode==1)return run<8,1,4,1>(s,N,M,x,w,type,out);
        if(mode==2)return run<4,1,4,2>(s,N,M,x,w,type,out);
        if(mode==3)return run<2,1,4,4>(s,N,M,x,w,type,out);
        if(mode==11){
            order::plain<256,1><<<dim3(1,N),256,0,s>>>(N,K,M,x,w,type,out);
            return true;
        }
        if(mode==12)return run<8,1,1,1>(s,N,M,x,w,type,out);
        if(mode==13)return run<4,1,1,2>(s,N,M,x,w,type,out);
        if(mode==14)return run<2,1,1,4>(s,N,M,x,w,type,out);
        return false;
    }
    switch(mode){
        case 1:return run<8,1,4>(s,N,M,x,w,type,out);
        case 2:return run<4,1,4>(s,N,M,x,w,type,out);
        case 3:return run<2,1,4>(s,N,M,x,w,type,out);
        case 4:return run<8,2,4>(s,N,M,x,w,type,out);
        case 5:return run<4,2,4>(s,N,M,x,w,type,out);
        case 6:return run<4,2,8>(s,N,M,x,w,type,out);
        case 7:return run<2,2,8>(s,N,M,x,w,type,out);
        case 8:return run<8,1,8>(s,N,M,x,w,type,out);
        case 9:return run<4,4,4>(s,N,M,x,w,type,out);
        case 10:return run<2,4,8>(s,N,M,x,w,type,out);
        default:return false;
    }
}
}} // vfhc::mad
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

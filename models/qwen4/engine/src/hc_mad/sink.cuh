#pragma once
// After native/mm.cuh and native/hc/hc.cuh. Scalar BF16 products only.
// The original scalar_mm chain in each lane never changes. An XOR at each
// stage sends one partial and retains one for the owner of the output bit.
namespace vfhc { namespace sink {
template<int Count,int D=16>
static __device__ __forceinline__ float butterfly(const float (&a)[Count]){
    if constexpr(Count==1){
        float x=a[0];
        #pragma unroll
        for(int d=D;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);
        return x;
    }else{
        float next[Count/2];bool high=bool(threadIdx.x&D);
        #pragma unroll
        for(int i=0;i<Count/2;++i){
            float lo=a[2*i],hi=a[2*i+1];
            float own=high?hi:lo;
            float peer=__shfl_xor_sync(0xffffffffu,high?lo:hi,D);
            next[i]=high?__fadd_rn(peer,own):__fadd_rn(own,peer);
        }
        return butterfly<Count/2,D/2>(next);
    }
}
template<int K,int R,int T,bool Finish>
static __global__ __launch_bounds__(128)
void scalar(int N,int M,const float* __restrict__ x,const unsigned short* __restrict__ w,
            const float* __restrict__ z,float* __restrict__ out,float* __restrict__ debug){
    static_assert((R*T)<=32&&((R*T)&(R*T-1))==0);
    static_assert(!Finish||(R==4&&K==256));
    int lane=threadIdx.x&31,ix=blockIdx.x*4+(threadIdx.x>>5),row=Finish?ix:ix*R;
    int n0=blockIdx.y*T;
    int a[T];
    #pragma unroll
    for(int t=0;t<T;++t)a[t]=(n0+t<N?n0+t:N-1)*K;
    float sums[R*T]={};
    #pragma unroll 4
    for(int j=lane;j<K;j+=32){
        float b[R];
        #pragma unroll
        for(int r=0;r<R;++r)b[r]=__uint_as_float(unsigned(w[(row+r*(Finish?2048:1))*K+j])<<16);
        #pragma unroll
        for(int t=0;t<T;++t){
            float v=x[a[t]+j];
            #pragma unroll
            for(int r=0;r<R;++r)sums[r*T+t]=fmaf(v,b[r],sums[r*T+t]);
        }
    }
    float v=butterfly<R*T>(sums);
    unsigned slot=(__brev(unsigned(lane))>>27);
    int c=slot%T,r=slot/T;
    if constexpr(!Finish){
        if(slot<R*T&&n0+c<N)out[(n0+c)*M+row+r]=v;
    }else{
        if(debug&&slot<4*T&&n0+c<N)debug[(n0+c)*8192+row+r*2048]=v;
        float s=detail::sigmoid(v);
        int n=n0+(lane&(T-1));float y=0.f;
        #pragma unroll
        for(int part=0;part<4;++part){
            unsigned src=__brev(unsigned(part*T+(lane&(T-1))))>>27;
            float gate=__shfl_sync(0xffffffffu,s,src);
            if(lane<T&&n<N)y=fmaf(z[n*8192+part*2048+row],gate,y);
        }
        if(lane<T&&n<N)out[n*2048+row]=.25f*y;
    }
}
template<int K,int R,int T,bool Finish=false>
static inline void go(cudaStream_t stream,int N,int M,const float* x,const void* w,const float* z,float* out,float* debug){
    dim3 grid(M/(4*R),(N+T-1)/T);
    scalar<K,R,T,Finish><<<grid,128,0,stream>>>(N,M,x,static_cast<const unsigned short*>(w),z,out,debug);
}
template<int K>
static inline bool mat(cudaStream_t s,int N,int M,const float* x,const void* w,float* out,int mode){
    switch(mode){
        case 1:go<K,1,4>(s,N,M,x,w,nullptr,out,nullptr);break;
        case 2:go<K,2,4>(s,N,M,x,w,nullptr,out,nullptr);break;
        case 3:go<K,2,8>(s,N,M,x,w,nullptr,out,nullptr);break;
        case 4:go<K,4,4>(s,N,M,x,w,nullptr,out,nullptr);break;
        case 5:go<K,4,8>(s,N,M,x,w,nullptr,out,nullptr);break;
        default:return false;
    }
    return true;
}
// Intended for the existing scalar_mm BF16 paths in PLE and final HC only.
// Keep before_mm hooks and the parent dispatch's eligibility tests intact.
static inline bool launch(cudaStream_t s,int N,int K,int M,const float* x,const void* w,int type,
                          float* out,int mode){
    if(type!=30||N<1||N>64||!x||!out||!w)return false;
    if(K==2048&&(M==8192||M==2048))return mat<2048>(s,N,M,x,w,out,mode);
    if(K==8192&&M==256)return mat<8192>(s,N,M,x,w,out,mode);
    if(K==256&&M==8192)return mat<256>(s,N,M,x,w,out,mode);
    return false;
}
static inline bool finish(cudaStream_t s,int N,const float* h,const void* w,int type,const float* z,
                          float* out,int mode,float* debug=nullptr){
    if(type!=30||N<1||N>64||!h||!w||!z||!out)return false;
    switch(mode){
        case 6:go<256,4,2,true>(s,N,8192,h,w,z,out,debug);break;
        case 7:go<256,4,4,true>(s,N,8192,h,w,z,out,debug);break;
        case 8:go<256,4,8,true>(s,N,8192,h,w,z,out,debug);break;
        default:return false;
    }
    return true;
}
}}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

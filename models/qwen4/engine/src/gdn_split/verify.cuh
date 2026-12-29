#pragma once
// Isolated verification only. Keep the engine's separate save_tail call
// after all old replay reads. No graph registration or runtime hook.
#include "variants.cuh"
namespace vfgdn {
template<int S,int V>
static __device__ __forceinline__ void replay(Values<S,V>& state,Recurrent a,
                                        int b,int h,int v,int lane,int keep) {
    int saved=(b*vf::tails*kh+(h&(kh-1)))*32+lane;
    #pragma unroll
    for(int t=0;t<vf::tails;t++)if(t<keep) {
        int slot=b*vf::tails+t;
        float g=a.tail_g[slot*vh+h];
        float4 k[32/S];
        #pragma unroll
        for(int i=0;i<32/S;i++)
            k[i]=reinterpret_cast<const float4*>(a.tail_k)[saved+t*(hk/4)+i*S];
        #pragma unroll
        for(int j=0;j<V;j++) {
            float u=a.tail_u[slot*hv+h*128+v+j];
            #pragma unroll
            for(int i=0;i<32/S;i++)
                state.mem[j][i]=rank1(state.mem[j][i],k[i],u,g);
        }
    }
    // Every reader of a given u belongs to this warp.
    __syncwarp();
}
template<int S,int V,int U,bool delayed>
static __device__ __forceinline__ void future(Values<S,V>& state,int start,int t,int h,int v,int lane,
                                  const float* z,const float* gb,float* y,float* tail) {
    Item<S,V> input[U];
    #pragma unroll
    for(int j=0;j<U;j++)input[j]=load<S,V>(start+t+j,h,v,lane,z,gb,delayed ? -1 : 0);
    #pragma unroll
    for(int j=0;j<U;j++) {
        auto& a=input[j];
        auto pred=dot(state,a.k);
        Dot<S,V> last{};
        if constexpr(delayed)last=dot(state,a.q);
        #pragma unroll
        for(int s=0;s<V;s++) {
            float u=a.beta*(a.value[s]-a.g*pred.v[s]);
            #pragma unroll
            for(int i=0;i<32/S;i++)state.mem[s][i]=rank1(state.mem[s][i],a.k[i],u,a.g);
            if(!lane)tail[(t+j-1)*hv+s]=u;
        }
        float* dst=y+(start+t+j)*hv+h*128+v;
        if constexpr(delayed)write(dst-hv,lane,last);
        else write(dst,lane,dot(state,a.q));
    }
}
template<int C,int S,int V,int U,bool delayed,int fixed=0>
static __global__ __launch_bounds__(C*S/V) void verify(int T,const int* __restrict__ pending,
                     const float* __restrict__ z,const float* __restrict__ gb,Recurrent r,float* __restrict__ y) {
    static_assert(S==8 || S==16 || S==32);
    static_assert(!(128%C) && !(C%V) && (C*S/V)%32==0 && C*S/V<=1024);
    static_assert(U==1 || U==2);
    const int b=blockIdx.y,h=blockIdx.x/(128/C),v=(blockIdx.x%(128/C))*C+(threadIdx.x/S)*V;
    const int lane=threadIdx.x%S,row=(b*vh+h)*128+v;
    const int count=fixed ? fixed : T,start=b*T;
    float4* dst=reinterpret_cast<float4*>(r.state)+row*32+lane;
    Values<S,V> state;
    #pragma unroll
    for(int j=0;j<V;j++) {
        #pragma unroll
        for(int i=0;i<32/S;i++)state.mem[j][i]=dst[32*j+i*S];
    }
    replay(state,r,b,h,v,lane,pending[b]);
    auto first=load<S,V>(start,h,v,lane,z,gb,0);
    step(state,first,dot(state,first.k));
    // The first new token is committed before any speculative rows.
    #pragma unroll
    for(int j=0;j<V;j++) {
        #pragma unroll
        for(int i=0;i<32/S;i++)dst[j*32+i*S]=state.mem[j][i];
    }
    if constexpr(!delayed)write(y+start*hv+h*128+v,lane,dot(state,first.q));
    auto tail=r.tail_u+b*vf::tails*hv+h*128+v;
    int t=1;
    for(;t+U<=count;t+=U)future<S,V,U,delayed>(state,start,t,h,v,lane,z,gb,y,tail);
    if constexpr(U>1)if(t<count)future<S,V,1,delayed>(state,start,t,h,v,lane,z,gb,y,tail);
    if constexpr(delayed) {
        int last=start+count-1;
        auto a=load<S,V>(last,h,v,lane,z,gb,0);
        write(y+last*hv+h*128+v,lane,dot(state,a.q));
    }
}
} // namespace vfgdn
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

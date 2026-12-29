#pragma once
// Isolated prompt recurrence for Volta. Never call for a speculative step.
// The no-pending ABI matches native recur<0>, including a sliced slot bank.
#include "../gdn.cuh"
namespace vfgdn {
using vf::Recurrent;
using vf::dot4;
using vf::rank1;
using vf::vh;
using vf::kh;
using vf::hv;
using vf::hk;
using vf::channels;
static_assert(vh==16 && kh==8 && hv==2048 && channels==4096);
template<int S,int V>
struct Item {
    float4 q[32/S],k[32/S];
    float g,beta,value[V];
};
template<int S,int V>
static __device__ __forceinline__ Item<S,V> load(int n,int h,int v,int lane,const float* z,const float* gb,int offset) {
    auto p=reinterpret_cast<const float4*>(z)+(n*(2*vh)+(h&(kh-1)))*32+lane;
    auto gb_ptr=gb+n*(2*vh)+h;
    Item<S,V> a;
    #pragma unroll
    for(int i=0;i<32/S;i++) {
        a.q[i]=p[i*S+offset*(channels/4)];
        a.k[i]=p[i*S+kh*32];
    }
    a.g=*gb_ptr;a.beta=gb_ptr[vh];
    #pragma unroll
    for(int i=0;i<V;i++)a.value[i]=z[n*channels+hv+h*128+v+i];
    return a;
}
template<int S,int V> struct Values {float4 mem[V][32/S];};
template<int S,int V> struct Dot {float v[V];};
template<int S,int V>
static __device__ __forceinline__ Dot<S,V> dot(const Values<S,V>& state,const float4* vector) {
    // Each lane owns the original lane + j*S. First resolve the original
    // xor distances >=S inside its registers. Follow with the same low
    // distances inside one disjoint group of S active lanes.
    constexpr int N=32/S;
    float a[V][N];
    #pragma unroll
    for(int j=0;j<V;j++) {
        #pragma unroll
        for(int i=0;i<N;i++)a[j][i]=dot4(state.mem[j][i],vector[i]);
    }
    #pragma unroll
    for(int d=N/2;d;d>>=1) {
        #pragma unroll
        for(int j=0;j<V;j++) {
            #pragma unroll
            for(int i=0;i<d;i++)a[j][i]+=a[j][i+d];
        }
    }
    #pragma unroll
    for(int d=S/2;d;d>>=1) {
        #pragma unroll
        for(int j=0;j<V;j++)a[j][0]+=__shfl_xor_sync(~0u,a[j][0],d,S);
    }
    Dot<S,V> out;
    #pragma unroll
    for(int j=0;j<V;j++)out.v[j]=a[j][0];
    return out;
}
template<int S,int V>
static __device__ __forceinline__ void step(Values<S,V>& state,const Item<S,V>& a,const Dot<S,V>& pred) {
    #pragma unroll
    for(int j=0;j<V;j++) {
        float delta=a.beta*(a.value[j]-a.g*pred.v[j]);
        #pragma unroll
        for(int i=0;i<32/S;i++)state.mem[j][i]=rank1(state.mem[j][i],a.k[i],delta,a.g);
    }
}
template<int S,int V>
static __device__ __forceinline__ void write(float* dst,int lane,const Dot<S,V>& value) {
    if(!lane) {
        #pragma unroll
        for(int j=0;j<V;j++)dst[j]=value.v[j]*.08838834764831844f;
    }
}
template<int S,int V,int U,bool delayed>
static __device__ __forceinline__ void group(Values<S,V>& state,int n,int h,int v,int lane,
                                           const float* z,const float* gb,float* y) {
    Item<S,V> input[U];
    #pragma unroll
    for(int j=0;j<U;j++)input[j]=load<S,V>(n+j,h,v,lane,z,gb,delayed ? -1 : 0);
    #pragma unroll
    for(int j=0;j<U;j++) {
        auto& a=input[j];
        auto pred=dot(state,a.k);
        float* out=y+(n+j)*hv+h*128+v;
        if constexpr(delayed) {
            // Readout at j-1 and prediction at j both see the pre-update state.
            auto last=dot(state,a.q);
            step(state,a,pred);
            write(out-hv,lane,last);
        } else {
            step(state,a,pred);
            write(out,lane,dot(state,a.q));
        }
    }
}
template<int C,int S,int V,int U,bool delayed>
static __global__ __launch_bounds__(C*S/V) void prompt(int T,const int*,
                     const float* __restrict__ z,const float* __restrict__ gb,
                     Recurrent r,float* __restrict__ y) {
    static_assert(S==8 || S==16 || S==32);
    static_assert(C>0 && !(128%C) && !(C%V) && (C*S/V)%32==0 && C*S/V<=1024);
    static_assert(U==1 || U==2 || U==4);
    const int b=blockIdx.y,h=blockIdx.x/(128/C),v=(blockIdx.x%(128/C))*C+(threadIdx.x/S)*V;
    const int lane=threadIdx.x%S,row=(b*vh+h)*128+v;
    float4* dst=reinterpret_cast<float4*>(r.state)+row*32+lane;
    Values<S,V> state;
    #pragma unroll
    for(int j=0;j<V;j++) {
        #pragma unroll
        for(int i=0;i<32/S;i++)state.mem[j][i]=dst[32*j+i*S];
    }
    int n=b*T,end=n+T;
    if constexpr(delayed) {
        auto first=load<S,V>(n,h,v,lane,z,gb,0);
        step(state,first,dot(state,first.k));n++;
    }
    #pragma unroll 1
    for(;n+U<=end;n+=U)group<S,V,U,delayed>(state,n,h,v,lane,z,gb,y);
    if constexpr(U!=1) {
        #pragma unroll 1
        for(;n<end;n++)group<S,V,1,delayed>(state,n,h,v,lane,z,gb,y);
    }
    if constexpr(delayed) {
        auto last=load<S,V>(end-1,h,v,lane,z,gb,0);
        write(y+(end-1)*hv+h*128+v,lane,dot(state,last.q));
    }
    #pragma unroll
    for(int j=0;j<V;j++) {
        #pragma unroll
        for(int i=0;i<32/S;i++)dst[j*32+i*S]=state.mem[j][i];
    }
}
} // namespace vfgdn
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

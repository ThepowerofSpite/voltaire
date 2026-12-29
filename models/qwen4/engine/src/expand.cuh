#pragma once
#include "mm.cuh"
#include <climits>
// Convert each dense GGUF sub-block to its ORIGINAL integer codes and
// exact binary32 scale/offset. This uses more memory to avoid decoding the same
// K-quants for every multiply. IQ4 is a lossless table expansion.
namespace vf {
namespace expand {
constexpr int tag=1100;
inline bool packed(int t){return t==8||t==12||t==13||t==14||t==23;}
inline bool affine(int t){return t==12||t==13;}
inline size_t bytes(int t,size_t n){return n+(t==8||t==23?n/8:n/4);}
struct Triple { int q;float a,b; };
template<int type>
static __device__ __forceinline__ Triple unpack(const Byte* w,int i){
    int b=i/256,j=i&255;
    if constexpr(type==8){
        const Byte* p=w+(i/32)*34;
        return {int((int8_t)p[2+(i&31)]),halfat(p),0.f};
    }else if constexpr(type==12||type==13){
        auto p=w+b*(type==12?144:176);
        int g=j>>5,offset=(g/2)*32+(j&31);
        int x=(p[(type==12?16:48)+offset]>>(4*(g&1)))&15;
        if constexpr(type==13)x+=((p[16+(j&31)]>>g)&1)*16;
        auto s=p+4;
        int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        return {x,halfat(p)*sc,-halfat(p+2)*mn};
    }else if constexpr(type==14){
        auto p=w+210*b;
        int lo=p[(j>>7)*64+(j&63)]>>(4*((j>>6)&1));
        int hi=p[128+(j>>7)*32+(j&31)]>>(2*((j>>5)&3));
        int q=(lo&15)+16*(hi&3)-32;
        return {q,halfat(p+208)*int((int8_t)p[192+(j>>4)]),0.f};
    }else{
        static_assert(type==23);
        auto p=w+136*b;int g=j/32;
        int m=((p[4+(g>>1)]>>(4*(g&1)))&15)|(((*(const uint16_t*)(p+2)>>(2*g))&3)<<4);
        int code=(p[8+g*16+(j&15)]>>(4*((j>>4)&1)))&15;
        return {int((int8_t)iqtable(code)),halfat(p)*(m-32),0.f};
    }
}
template<int type>
static __global__ void scatter(const Byte* src,Byte* dst,float* meta,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n){
        Triple v=unpack<type>(src,i);
        dst[i]=Byte(v.q);
        if constexpr(type==12||type==13){
            if(!(i&31))((float2*)meta)[i/32]=make_float2(v.a,v.b);
        }else if constexpr(type==14){
            if(!(i&15))meta[i/16]=v.a;
        }else if(!(i&31))meta[i/32]=v.a;
    }
}
inline void convert(cudaStream_t s,int type,const Byte* src,Byte* dst,float* meta,int n){
    switch(type){
#define VF_EXPAND_CASE(t) case t:scatter<t><<<(n+255)/256,256,0,s>>>(src,dst,meta,n);return
        VF_EXPAND_CASE(8);VF_EXPAND_CASE(12);VF_EXPAND_CASE(13);VF_EXPAND_CASE(14);VF_EXPAND_CASE(23);
#undef VF_EXPAND_CASE
    }
    throw std::runtime_error("bad expanded matrix type");
}
inline void stage(cudaStream_t s,Weight& w,Byte* tmp,size_t cap){
    size_t elems=size_t(w.k)*w.m;
    int rows=int(cap/(w.bytes/w.m));
    require(rows>0&&w.l==1&&elems<=size_t(INT_MAX)&&w.k%256==0,"expand shape");
    auto* dst=(Byte*)w.dev;
    float* meta=(float*)(dst+elems);
    int group=w.type==8||w.type==23?32:16;
    for(int row=0;row<w.m;row+=rows){
        int r=std::min(rows,w.m-row);
        check(cudaMemcpyAsync(tmp,w.host+row*(w.bytes/w.m),r*(w.bytes/w.m),cudaMemcpyHostToDevice,s),"compressed rows");
        convert(s,w.type,tmp,dst+row*w.k,meta+(row*w.k/group),r*w.k);
    }
    w.type+=tag;w.bytes=bytes(w.type-tag,elems);
}
static __global__ void make_x(const float* x,Byte* dst,float2* meta,int n){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n){
        float f=x[i];float a=warpMax(fabsf(f));float d=a/127.f;
        int v=a==0.f?0:int(roundf(f/d));
        dst[i]=Byte(v);
        float sum=warpSum(float(v));
        if(!(i&31)){
            float h=__half2float(__float2half_rn(d));
            meta[i/32]=make_float2(h,h*sum);
        }
    }
}
inline __device__ int dot(int4 a,int4 b){
    return __dp4a(a.x,b.x,__dp4a(a.y,b.y,__dp4a(a.z,b.z,__dp4a(a.w,b.w,0))));
}
// One warp owns an output row. A lane dots a consecutive vector of 16
// integers. Pair adjacent lanes for shared scales by duplicating the metadata
// load. Split an affine bias across an even/odd lane pair exactly once.
template<int K,int tile,int kind,bool Push=false>
static __global__ __launch_bounds__(128) void product(int N,int M,const int4* __restrict__ x,const float2* __restrict__ xm,
                                             const int4* __restrict__ w,const float* __restrict__ wm,float* __restrict__ y,
                                             float* __restrict__ peer=nullptr){
    int r=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31,t0=blockIdx.y*tile;
    if(r>=M)return;
    float a[tile]={};
    #pragma unroll 2
    for(int k=l;k<K/16;k+=32){
        int ii=r*(K/16)+k;
        int4 weight=w[ii];
        float d,b;
        if constexpr(kind==2){
            auto meta=((const float2*)wm)[ii/2];
            d=meta.x;b=(l&1)?0.f:meta.y;
        }else d=wm[kind==1?ii:ii/2];
        #pragma unroll
        for(int j=0;j<tile;j++){
            int n=t0+j,v=n*(K/16)+k;
            if(n<N){
                int p=dot(weight,x[v]);
                auto m=xm[v/2];
                float f=d*m.x;
                a[j]=fmaf(f,float(p),a[j]);
                if constexpr(kind==2)a[j]=fmaf(b,m.y,a[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<tile;j++){
        float f=warpSum(a[j]);
        if(l==0&&t0+j<N){
            int idx=(t0+j)*M+r;
            y[idx]=f;
            if constexpr(Push)peer[idx]=f;
        }
    }
}
template<int K,int tile> inline void call(cudaStream_t s,int N,int M,int t,const Byte* w,const Byte* x,float* y,float* peer=nullptr){
    dim3 grid((M+3)/4,(N+tile-1)/tile);
#define VF_PRODUCT(q) do{ if(peer) product<K,tile,q,true><<<grid,128,0,s>>>(N,M,(const int4*)x,(const float2*)(x+N*K),(const int4*)w,(const float*)(w+size_t(M)*K),y,peer); \
    else product<K,tile,q,false><<<grid,128,0,s>>>(N,M,(const int4*)x,(const float2*)(x+N*K),(const int4*)w,(const float*)(w+size_t(M)*K),y,nullptr); }while(0)
    if(affine(t))VF_PRODUCT(2);
    else if(t==14)VF_PRODUCT(1);
    else VF_PRODUCT(0);
#undef VF_PRODUCT
}
template<int K> inline void run(cudaStream_t s,int N,int M,int t,const Byte* w,const Byte* x,float* y,int tile,float* peer=nullptr){
    if(N==1)call<K,1>(s,N,M,t,w,x,y,peer);
    else if(N==2)call<K,2>(s,N,M,t,w,x,y,peer);
    else if(N<=4||tile==4)call<K,4>(s,N,M,t,w,x,y,peer);
    else call<K,8>(s,N,M,t,w,x,y,peer);
}
inline void mat(cudaStream_t s,int N,const float* src,const Weight& w,float* dst,int tile,float* peer=nullptr){
    auto* x=(Byte*)tmpq;
    int K=w.k,M=w.m,t=w.type-tag;
    require(packed(t)&&size_t(N)*K*5/4<=tmpcount*sizeof(QuantRow),"expanded matmul");
    make_x<<<(N*K+255)/256,256,0,s>>>(src,x,(float2*)(x+N*K),N*K);
    switch(K){
#define VF_K(k) case k:run<k>(s,N,M,t,(const Byte*)w.dev,x,dst,tile,peer);return
        VF_K(512);VF_K(2048);VF_K(4096);
#undef VF_K
    }
    throw std::runtime_error("unsupported expand K");
}
} // expand
} // vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

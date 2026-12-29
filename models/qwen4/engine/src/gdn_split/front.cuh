#pragma once
// Derived from the supplied Chronos 1 kernels. TP2 prefill only. Use this build’s explicit flags.
namespace vf_front {
using namespace vf;
static_assert(channels==4096 && projection==6144 && vh==16 && conv_ring==16);
template<int Tile>
static __global__ void stripe(int T,const int* pos,const float* __restrict__ x,
    const float4* w,float* __restrict__ ring,float* __restrict__ z) {
    const int b=blockIdx.y, i=blockIdx.x*128+threadIdx.x, t0=blockIdx.z*Tile;
    int s=pos[b];
    auto r=ring+b*conv_ring*channels+i;
    auto p=x+(b*T+t0)*projection+i;
    float4 c=w[i];
    float a=t0?p[-3*projection]:(s>=3?r[((s-3)&15)*channels]:0.f);
    float d=t0?p[-2*projection]:(s>=2?r[((s-2)&15)*channels]:0.f);
    float e=t0?p[-projection]:(s>=1?r[((s-1)&15)*channels]:0.f);
    #pragma unroll 4
    for(int t=0;t<Tile;t++){
        float f=p[t*projection];
        float y=fmaf(f,c.w,fmaf(e,c.z,fmaf(d,c.y,a*c.x)));
        z[(b*T+t0+t)*channels+i]=y*sigmoid(y);
        a=d;d=e;e=f;
    }
    // Only stripe zero accesses the ring. Same thread consumes the old halo
    // and refreshes that channel from immutable input. No grid barrier.
    if(!t0){
        #pragma unroll 4
        for(int t=T-16;t<T;t++)r[((s+t)&15)*channels]=p[t*projection];
    }
}
__device__ __forceinline__ float silu4(float a,float d,float e,float f,float4 c){
    float y=fmaf(f,c.w,fmaf(e,c.z,fmaf(d,c.y,a*c.x)));
    return y*sigmoid(y);
}
template<int Tile>
static __global__ void fused(int T,const int* pos,const float4* __restrict__ x,
    const float4* w,float4* __restrict__ ring,float4* __restrict__ z) {
    constexpr int P=projection/4,C=channels/4;
    int b=blockIdx.y,i=blockIdx.x*128+threadIdx.x,t0=blockIdx.z*Tile,s=pos[b];
    auto p=x+(b*T+t0)*P+i;
    auto r=ring+b*16*C+i;
    const float4 zero=make_float4(0,0,0,0);
    float4 a=t0?p[-3*P]:(s>=3?r[((s-3)&15)*C]:zero);
    float4 d=t0?p[-2*P]:(s>=2?r[((s-2)&15)*C]:zero);
    float4 e=t0?p[-P]:(s>=1?r[((s-1)&15)*C]:zero);
    float4 cx=w[4*i],cy=w[4*i+1],cz=w[4*i+2],cw=w[4*i+3];
    #pragma unroll 1
    for(int t=0;t<Tile;t++){
        float4 f=p[t*P];
        float4 v=make_float4(silu4(a.x,d.x,e.x,f.x,cx),silu4(a.y,d.y,e.y,f.y,cy),
                            silu4(a.z,d.z,e.z,f.z,cz),silu4(a.w,d.w,e.w,f.w,cw));
        if(i<hv/4){
            float inv=rsqrtf(warpSum(dot4(v,v))+1.e-6f);
            v=make_float4(v.x*inv,v.y*inv,v.z*inv,v.w*inv);
        }
        z[(b*T+t0+t)*C+i]=v;
        a=d;d=e;e=f;
    }
    if(!t0)for(int t=T-16;t<T;t++)r[((s+t)&15)*C]=p[t*P];
}
static __global__ void gates(const float* ba,const float* bias,const float* a,float* gb){
    int j=blockIdx.x*128+threadIdx.x,h=j%vh,i=(j/vh)*(2*vh)+h;
    float r=ba[i+vh]+bias[h];
    float log1p_exp=r>20.f?r:log1pf(expf(r));
    gb[i]=expf(a[h]*log1p_exp);
    gb[i+vh]=sigmoid(ba[i]);
}
// Independent flags for the post-vfstream4 native lab. Never use the
// Chronos experiment's plan numbers in this code path.
constexpr int fused_bit=1<<12;
constexpr int stripe_bit=1<<13;
constexpr int both=fused_bit|stripe_bit;
static inline bool run(int flags,int b,int t,const int* pos,const float* x,const float4* w,
                       float* ring,float* z,const float* ba,const float* bias,const float* a,
                       float* gb,cudaStream_t stream){
    if(!(flags&both)||t<32||t%32)return false;
    if(flags&fused_bit){
        fused<16><<<dim3(channels/512,b,t/16),128,0,stream>>>(t,pos,(const float4*)x,w,(float4*)ring,(float4*)z);
        gates<<<b*t*vh/128,128,0,stream>>>(ba,bias,a,gb);
    }else{
        stripe<32><<<dim3(channels/128,b,t/32),128,0,stream>>>(t,pos,x,w,ring,z);
        factors<<<dim3(vh/4,b*t),128,0,stream>>>((float4*)z,ba,bias,a,gb);
    }
    vf::check(cudaPeekAtLastError(),"GDN front");
    return true;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

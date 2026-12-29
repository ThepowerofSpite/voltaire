#pragma once
#include "mm.cuh"
namespace vf {
#ifdef VF_TP
constexpr int splits=2;
#else
constexpr int splits=1;
#endif
constexpr int qsa_heads=2/splits;
constexpr int vh=32/splits,kh=vh/2,hk=kh*128,hv=vh*128,channels=2*hv,projection=3*hv;

// One bank of states per recurrent layer. Each tentative step stores only
// the two vectors and scale for its outer product. The next call replays the
// accepted prefix in order with the same FMA association as the serial loop.
#ifdef VF_LOOKAHEAD8
constexpr int max_width=8, out_rows=64, tails=max_width-1, conv_ring=16;
#else
constexpr int max_width=4, out_rows=32, tails=max_width-1, conv_ring=8;
#endif
static_assert(conv_ring>=3+tails&&(conv_ring&(conv_ring-1))==0);
struct Recurrent {
    float *state,*history,*tail_k,*tail_u,*tail_g;
    static constexpr size_t count(int b){return size_t(b)*(vh*128*128+conv_ring*channels+tails*(hk+hv+vh));}
    static Recurrent bind(float* p,int b){
        float *h=p+size_t(b)*vh*128*128,*k=h+b*conv_ring*channels,*u=k+b*tails*hk;
        return {p,h,k,u,u+b*tails*hv};
    }
};
static __global__ void conv(int T,const int* pos,const float* __restrict__ x,const float4* __restrict__ w,
                             float* __restrict__ ring,float* __restrict__ z){
    int b=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 c=w[i];
    ring+=b*conv_ring*channels+i;
    int s=pos[b];
    float a=s>=3?ring[((s-3)&(conv_ring-1))*channels]:0.f;
    float d=s>=2?ring[((s-2)&(conv_ring-1))*channels]:0.f;
    float e=s>=1?ring[((s-1)&(conv_ring-1))*channels]:0.f;
    for(int t=0;t<T;t++){
        int n=b*T+t;
        float f=x[n*projection+i];
        float y=fmaf(f,c.w,fmaf(e,c.z,fmaf(d,c.y,a*c.x)));
        z[n*channels+i]=y*sigmoid(y);
        if (t+conv_ring>=T) ring[((s+t)&(conv_ring-1))*channels]=f;
        a=d;d=e;e=f;
    }
}
inline __device__ float dot4(float4 a,float4 b){
    return fmaf(a.x,b.x,fmaf(a.y,b.y,fmaf(a.z,b.z,a.w*b.w)));
}
inline __device__ float4 rank1(float4 a,float4 k,float u,float g){
    return make_float4(fmaf(u,k.x,g*a.x),fmaf(u,k.y,g*a.y),
                       fmaf(u,k.z,g*a.z),fmaf(u,k.w,g*a.w));
}
static __global__ void factors(float4* z,const float* ba,const float* bias,const float* a,float* gb){
    int n=blockIdx.y,h=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31;
    int i=(n*(2*vh)+h)*32+l;
    float4 v=z[i];
    float inv=rsqrtf(warpSum(dot4(v,v))+1.e-6f);
    z[i]=make_float4(v.x*inv,v.y*inv,v.z*inv,v.w*inv);
    if(l==0){
        float r=ba[n*(2*vh)+vh+h]+bias[h];
        float log1p_exp=r>20.f?r:log1pf(expf(r));
        gb[n*(2*vh)+h]=expf(a[h]*log1p_exp);
        gb[n*(2*vh)+vh+h]=sigmoid(ba[n*(2*vh)+h]);
    }
}
template<int W,bool Interleave=false>
static __global__ __launch_bounds__(128) void recur(int T,const int* __restrict__ pending,
                                    const float* __restrict__ z,const float* __restrict__ gb,
                                    Recurrent r,float* __restrict__ y){
    int b=blockIdx.y,h=blockIdx.x>>5,v=(blockIdx.x&31)*4+(threadIdx.x>>5),l=threadIdx.x&31;
    int kh_idx=Interleave?(h>>1):(h&(kh-1));
    int seq=b*vh+h,row=seq*128+v;
    float4* state=(float4*)r.state+row*32+l;
    float4 mem=*state;
    int saved_k=(b*tails*kh+kh_idx)*32+l;
    int saved_u=(b*tails*vh+h)*128+v;
    if constexpr(W>1){
        int keep=pending[b];
        #pragma unroll
        for(int j=0;j<tails;j++)if(j<keep){
            float4 key=((float4*)r.tail_k)[saved_k+j*(hk/4)];
            mem=rank1(mem,key,r.tail_u[saved_u+j*hv],r.tail_g[(b*tails+j)*vh+h]);
        }
    }
    for(int t=0;t<(W?W:T);t++){
        int n=b*T+t,qidx=(n*(2*vh)+kh_idx)*32+l,vi=n*hv+h*128+v;
        float4 q=((const float4*)z)[qidx], k=((const float4*)z)[qidx+kh*32];
        float g=gb[n*(2*vh)+h], beta=gb[n*(2*vh)+vh+h];
        float pred=warpSum(dot4(mem,k));
        float delta=beta*(z[n*channels+hv+h*128+v]-g*pred);
        mem=rank1(mem,k,delta,g);
        float out=warpSum(dot4(mem,q));
        if(!l)y[vi]=out*.08838834764831844f;
        if constexpr(W>1){
            if(!t)*state=mem;
            else{
                if(!l)r.tail_u[saved_u+(t-1)*hv]=delta;
                // tail_k and tail_g have several readers, update separately.
            }
        }
    }
    if constexpr(!W)*state=mem;
}
static __global__ void save_tail(Recurrent r,const float* z,const float* gb){
    int i=blockIdx.x*256+threadIdx.x,b=blockIdx.y,j=blockIdx.z;
    int n=b*(gridDim.z+1)+j+1,d=b*tails+j;
    r.tail_k[d*hk+i]=z[n*channels+hk+i];
    if(i<vh)r.tail_g[d*vh+i]=gb[n*(2*vh)+i];
}
static __global__ void gated(float4* y,const float4* __restrict__ x,const float4* __restrict__ w){
    int j=blockIdx.x*blockDim.x+threadIdx.x, l=j&31;
    float4 v=y[j], z=x[(j/(hv/4))*(projection/4)+channels/4+(j%(hv/4))],s=w[l];
    float a=rsqrtf(warpSum(dot4(v,v))*(1.f/128)+1.e-6f);
    y[j]=make_float4((a*v.x)*s.x*sigmoid(z.x),(a*v.y)*s.y*sigmoid(z.y),
                     (a*v.z)*s.z*sigmoid(z.z),(a*v.w)*s.w*sigmoid(z.w));
}
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

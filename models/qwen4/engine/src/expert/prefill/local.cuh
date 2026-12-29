#pragma once
// Isolated TP2 direct-IQ timing experiments on SM70. Never use within the
// VFP1 snapshot hook, which describes the engine's original queue only.
#include "../tp.cuh"
#include <initializer_list>
#if !defined(VFEXPERT_TPDIRECT) || !defined(VFEXPERT_DIRECT2) || !defined(VFEXPERT_DIRECT3) || !defined(VFEXPERT_HMMA)
#error "TP2 direct IQ2 + IQ3 + HMMA required"
#endif
#if defined(VFEXPERT_HQ8) || defined(VFEXPERT_HSPLIT)
#error "This path compares against direct FP16 HMMA"
#endif
namespace vfexpert { namespace local {
namespace d=::vfexpert::detail;
using U=unsigned;
static_assert(d::hmma_p==16 && d::hmma_min==128 && d::threads==128);
constexpr int GU=8, DOWN=32, history_words=257;
constexpr int max_jobs(int n,int p) {
    const int s=8*n,q=(s+p-1)/p+256;
    return q<s?q:s;
}
inline size_t scratch_bytes(int n) {
    size_t z=tp_scratch_bytes(n);
#ifdef VFE_PREFILL_WIDE
    for(int p:{24,32}) {
        size_t q=size_t(n)*4096+4*(1+max_jobs(n,p)*p);
        if(q>z)z=q;
    }
#endif
    return z+8;
}
static __device__ __forceinline__ int flip(int k) {
    // Swap the 32-value group and its eight-value subindex. Each octet
    // reads the same weights in the same order. Four 16 B requests now
    // address 64 adjacent bytes from the activation row.
    return (k&~120)|((k&24)<<2)|((k&96)>>2);
}
static __global__ void prepare(const float * src,__half * dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto v=reinterpret_cast<const float4 *>(src)[i];
    auto * p=reinterpret_cast<__half2 *>(dst+flip(i*4));
    p[0]=__floats2half2_rn(v.x,v.y);
    p[1]=__floats2half2_rn(v.z,v.w);
}
static __device__ __forceinline__ uint2 scaled(U v,__half2 s) {
    // 0x64xx -> 1024 + 2*q. 1039 is exactly representable.
    const U a=__byte_perm(v,0x64u,0x4140u),b=__byte_perm(v,0x64u,0x4342u);
    const auto off=__float2half2_rn(1039.0f);
    const auto x=__hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&a),off),s);
    const auto y=__hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&b),off),s);
    return make_uint2(*reinterpret_cast<const U *>(&x),*reinterpret_cast<const U *>(&y));
}
template<class T> static __device__ __forceinline__ void unpack(d::HWords w,int j,uint2& a,uint2& b) {
    if constexpr(std::is_same_v<T,d::Direct>) {
        U q=j==0?w.lo:j==1?w.hi:j==2?w.aux:w.h;
        const auto s=__float2half2_rn(w.d0);
        a=scaled((q<<1)&0x1e1e1e1eu,s);
        b=scaled((q>>3)&0x1e1e1e1eu,s);
    } else d::hmma_eight<T>(w,j,a,b);
}
template<int P>
static __global__ void ordinary(const int * ids,int n,int * q) {
    d::make_queue<P>(ids,n*8,q);
}
// Exact counts decide eligibility. Optional history changes only scheduling
// priority. Bins 0,1,2 hold >8-live jobs by predicted demand, 3 holds <=8.
// Every input index owns a unique position in its expert's run.
static __global__ void order(const int * ids,int slots,int * q,int * head,int * history) {
    __shared__ int count[257],start[257],last[257],key[max_tokens*8],bins[4];
    int t=threadIdx.x;
    if(t<4)bins[t]=0;
    if(t<2)head[t]=0;
    for(int i=t;i<257;i+=256)count[i]=0;
    __syncthreads();
    for(int i=t;i<slots;i+=256) {
        int e=ids[i];
        if(unsigned(e)>=256u)e=256;
        key[i]=(e<<16)|atomicAdd(count+e,1);
    }
    __syncthreads();
    for(int e=t;e<257;e+=256) {
        int c=count[e],wide=(c+7)/16;
        int prior=history?history[e]:0;
        if(history)history[e]=(prior+3*c+2)/4;
        int bucket=prior>=32?0:prior>=16?1:2;
        if(wide)start[e]=(bucket<<16)|atomicAdd(bins+bucket,wide);
        if(c>16*wide)last[e]=atomicAdd(bins+3,1);
    }
    __syncthreads();
    const int heavy=bins[0]+bins[1]+bins[2];
    if(!t)q[0]=heavy+bins[3];
    for(int i=t;i<slots;i+=256) {
        int e=key[i]>>16,r=key[i]&65535,c=count[e];
        const int wide=(c+7)/16,tail=r>=16*wide;
        int dest;
        if(tail)dest=16*(heavy+last[e])+(r&15);
        else {
            int packed=start[e],bucket=packed>>16;
            int offset=bucket==0?0:bucket==1?bins[0]:bins[0]+bins[1];
            dest=16*(offset+(packed&65535))+r;
        }
        q[1+dest]=i;
        if(r+1==c)for(int j=1;j<16-(r&15);++j)q[1+dest+j]=-1;
    }
}
// Fold matching coordinates across quads while retaining only the half
// assigned to the current destination lane. The XOR order remains 4 then 8.
template<int Step> static __device__ __forceinline__ float exchanged(float a,float b,int lane) {
    const float keep=lane&Step?b:a, send=lane&Step?a:b;
    return keep+__shfl_xor_sync(0xffffffffu,send,Step);
}
template<int J> static __device__ __forceinline__ float folded(const float (&x)[8],int lane) {
    const float ab=exchanged<4>(x[J],x[J+4],lane);
    const float cd=exchanged<4>(x[J+2],x[J+6],lane);
    return exchanged<8>(ab,cd,lane);
}
template<class T,int K,int P,bool Stripe,bool Scatter=false,bool Explicit=false>
static __device__ __forceinline__ void tile(const void * w,const void * gate,const __half * x,
                            const int * ids,const int * work,void * dst,int bx) {
    constexpr bool gu=K==2048;
    constexpr int M=gu?256:2048, rows=gu?8:16, parts=P/8;
    const int lane=threadIdx.x&31,quad=(lane>>2)&3,oct=(lane&3)+4*(lane>>4);
    const int row=(Explicit?bx:bx*4+(threadIdx.x/32))*rows;
    const int expert=ids[work[0]];
    float c[2][parts][8]={};
    if(unsigned(expert)<256u) {
        const int base=expert*2048+(row+oct)*(K/256);
        const uint4 * act[parts];
#pragma unroll
        for(int z=0;z<parts;++z) {
            int k=work[8*z+oct];
            int r=k<0?0:gu?k/8:k;
            act[z]=reinterpret_cast<const uint4 *>(x+r*K);
        }
#pragma unroll 1
        for(int g=quad;g<K/32;g+=4) {
            const int b=base+(g>>3);
            auto u=d::hmma_view<T,2>(w,b,g&7,false);
            auto v=d::hmma_view<T,2>(gu?gate:w,b+(gu?0:8*(K/256)),g&7,false);
#pragma unroll
            for(int j=0;j<4;++j) {
                uint2 a,b1,d1,e;
                unpack<T>(u,j,a,b1);unpack<T>(v,j,d1,e);
#pragma unroll
                for(int z=0;z<parts;++z) {
                    uint4 r=act[z][Stripe?((g&~3)*4+4*j+quad):4*g+j];
                    auto lo=make_uint2(r.x,r.y),hi=make_uint2(r.z,r.w);
                    d::vol_mma(c[0][z],lo,a);d::vol_mma(c[1][z],lo,d1);
                    d::vol_mma(c[0][z],hi,b1);d::vol_mma(c[1][z],hi,e);
                }
            }
        }
    }
    if constexpr(Scatter) {
        int ox=row+(lane&2)+(lane&4);
#pragma unroll
        for(int z=0;z<parts;++z) {
            float a=folded<0>(c[0][z],lane),b=folded<1>(c[0][z],lane);
            float u=folded<0>(c[1][z],lane),v=folded<1>(c[1][z],lane);
            int slot=work[8*z+(lane&1)+4*(lane>>4)+((lane>>2)&2)];
            if(slot>=0) {
                if constexpr(gu) {
                    auto h=static_cast<__half *>(dst)+slot*M+(Stripe?flip(ox):ox);
                    *reinterpret_cast<__half2 *>(h)=__floats2half2_rn(d::silu_mul(u,a),d::silu_mul(v,b));
                } else {
                    auto o=static_cast<float *>(dst)+slot*M+ox;
                    *reinterpret_cast<float2 *>(o)=make_float2(a,b);
                    *reinterpret_cast<float2 *>(o+8)=make_float2(u,v);
                }
            }
        }
    } else {
#pragma unroll
    for(int z=0;z<parts;++z) {
#pragma unroll
        for(int j=0;j<8;j+=2) {
            float a=d::join4(c[0][z][j]),b=d::join4(c[0][z][j+1]);
            float u=d::join4(c[1][z][j]),v=d::join4(c[1][z][j+1]);
            int slot=work[8*z+(lane&1)+4*(lane>>4)+(j&2)];
            int ox=row+(lane&2)+(j&4);
            if(quad==0 && slot>=0) {
                if constexpr(gu) {
                    auto h=static_cast<__half *>(dst)+slot*M+(Stripe?flip(ox):ox);
                    *reinterpret_cast<__half2 *>(h)=__floats2half2_rn(d::silu_mul(u,a),d::silu_mul(v,b));
                } else {
                    auto o=static_cast<float *>(dst)+slot*M+ox;
                    *reinterpret_cast<float2 *>(o)=make_float2(a,b);
                    *reinterpret_cast<float2 *>(o+8)=make_float2(u,v);
                }
            }
        }
    }
    }
}
template<class T,int K,int P,bool Stripe,bool Tails>
static __global__ __launch_bounds__(128) void stat(const void *w,const void *g,const __half *x,
                 const int *ids,const int *q,void *dst) {
    if(blockIdx.y>=unsigned(q[0]))return;
    const int * work=q+1+P*blockIdx.y;
    if constexpr(Tails) {
        if(work[8]<0){tile<T,K,8,Stripe>(w,g,x,ids,work,dst,blockIdx.x);return;}
    }
    tile<T,K,P,Stripe>(w,g,x,ids,work,dst,blockIdx.x);
}
template<class T,int K>
static __global__ __launch_bounds__(128) void claim(const void *w,const void *g,const __half *x,
                 const int *ids,const int *q,void *dst,int *head) {
    __shared__ int start;
    constexpr int span=K==2048?GU:DOWN;
    constexpr int chunk=2;
    const int end=q[0]*span;
    for(int k=0;k<end;k+=chunk) {
        if(!threadIdx.x)start=atomicAdd(head,chunk);
        __syncthreads();
        int first=start;
        if(first>=end)return;
#pragma unroll 1
        for(int j=first;j<first+chunk;++j) {
            const int *work=q+1+16*(j/span);
            if(work[8]<0)tile<T,K,8,true>(w,g,x,ids,work,dst,j%span);
            else tile<T,K,16,true>(w,g,x,ids,work,dst,j%span);
        }
        __syncthreads();
    }
}
template<class T,int K>
inline void kernel(cudaStream_t s,int n,const void *w,const void *g,const __half *x,const int *ids,
                   const int *q,void *dst,int *head,int mode,int p) {
    const dim3 grid(K==2048?GU:DOWN,max_jobs(n,p));
#define VFE_RUN(P,S,A) stat<T,K,P,S,A><<<grid,128,0,s>>>(w,g,x,ids,q,dst)
    if(mode==1){VFE_RUN(16,true,false);}
    else if(mode==4)claim<T,K><<<480,128,0,s>>>(w,g,x,ids,q,dst,head);
    else if(mode==6){VFE_RUN(16,false,false);}
#ifdef VFE_PREFILL_WIDE
    else if(mode==7){VFE_RUN(24,true,false);}
    else if(mode==8){VFE_RUN(32,true,false);}
#endif
    else {VFE_RUN(16,true,true);}
#undef VFE_RUN
}
template<int K>
inline void dispatch(cudaStream_t s,int n,int type,const void *w,const void *g,const __half *x,const int *ids,
                     const int *q,void *dst,int *head,int mode,int p) {
#define VFE_SUB(T) kernel<d::T,K>(s,n,w,g,x,ids,q,dst,head,mode,p)
    switch(type) {
      case direct_iq3_s: VFE_SUB(Direct);break;
      case direct_iq3_xxs: VFE_SUB(IQ3XXSDirect);break;
      case direct_iq2: VFE_SUB(IQ2Direct);break;
      default: d::invalid("direct TP2 prefill type");
    }
#undef VFE_SUB
}
inline bool eligible(int t) {return t==direct_iq3_s||t==direct_iq3_xxs||t==direct_iq2;}
// mode 0 baseline, 1 stripe, 2 stripe + short tails, 3 large jobs first,
// 4 plus CTA-leader local claims, 5 history priority, 6 nibble only,
// 7/8 optional uniform P24/32 stripe. History must be initialized to zero
// per logical layer and rank. All variants retain the stock DP4A fallback.
inline void launch(cudaStream_t s,int n,const float *x,const int *ids,const void *gate,int tg,
                   const void *up,int tu,const void *down,int td,float *out,void *scratch,
                   int mode,int *history=nullptr) {
    if(!mode || n<128 || n>max_tokens || tg!=tu || !eligible(tu) || !eligible(td) ||
       ((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u)) {
        tplaunch(s,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch||mode<1||(mode==5&&!history))
        d::invalid("TP2 local arguments");
    auto act=reinterpret_cast<__half *>(out);
    auto h=static_cast<__half *>(scratch);
    auto q=reinterpret_cast<int *>(h+n*8*256);
    int p=16;
#ifdef VFE_PREFILL_WIDE
    if(mode>8)d::invalid("TP2 local mode");
    if(mode==7)p=24;
    if(mode==8)p=32;
#else
    if(mode>6)d::invalid("TP2 local mode");
#endif
    int *head=q+1+max_jobs(n,p)*p;
    if(mode>=3&&mode<=5)order<<<1,256,0,s>>>(ids,8*n,q,head,mode==5?history:nullptr);
#ifdef VFE_PREFILL_WIDE
    else if(mode==7)ordinary<24><<<1,256,0,s>>>(ids,n,q);
    else if(mode==8)ordinary<32><<<1,256,0,s>>>(ids,n,q);
#endif
    else d::hmma_schedule<<<1,256,0,s>>>(ids,8*n,q);
    if(mode==6)d::hmma_input<<<n*2,256,0,s>>>(x,act);
    else prepare<<<n*2,256,0,s>>>(x,act);
    dispatch<2048>(s,n,tu,up,gate,act,ids,q,h,head,mode,p);
    dispatch<256>(s,n,td,down,nullptr,h,ids,q,out,head+1,mode,p);
}
} } // namespace vfexpert::local
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

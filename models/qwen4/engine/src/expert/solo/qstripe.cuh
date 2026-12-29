#pragma once
// Optional compact decode only. Include after expert.cuh. Normal size Q8
// scratch, row-striped word layout, one signed group decode for all slots.
#if !defined(VFEXPERT_GROUP) || !defined(VFEXPERT_TAILS) || !defined(VFEXPERT_COMPACT)
#error "qstripe requires GROUP, TAILS and COMPACT"
#endif
namespace vfexpert { namespace solo {
namespace d=::vfexpert::detail;
using U=uint32_t;
constexpr int cta=128;
template<int G,int V=1>
static __global__ void stripe(const float * src,U * dst) {
    __shared__ U q[8][9];
    const int t=threadIdx.x,l=t&31,w=t>>5;
    const float a=src[blockIdx.x*256+t];
    float mx=fabsf(a);
#pragma unroll
    for(int step=16;step;step>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,step));
    const float scale=mx/127.0f;
    U v=mx==0.f ? 0u : U(int(roundf(a/scale)))&255u;
    v|=__shfl_down_sync(0xffffffffu,v,1)<<8;
    v|=__shfl_down_sync(0xffffffffu,v,2)<<16;
    if(!(l&3))q[w][l/4]=v;
    if(!l)q[w][8]=__float_as_uint(__half2float(__float2half_rn(scale)));
    __syncthreads();
    const int r=blockIdx.x/(G/8),first=(blockIdx.x%(G/8))*8;
    if constexpr(V==1) {
        if(t<72)dst[r*(G*9)+first+(t&7)+(t>>3)*G]=q[t&7][t>>3];
    } else {
        static_assert(V==2 || V==4);
        if(t<64) {
            const int group=(t/V)&7,word=t%V,plane=t/(8*V);
            dst[r*(G*9)+V*(first+group+plane*G)+word]=q[group][plane*V+word];
        } else if(t<72)dst[r*(G*9)+first+(t&7)+8*G]=q[t&7][8];
    }
}
struct Group {d::HWords w;float d0;int sc;};
template<class T,bool paired=false>
static __device__ __forceinline__ Group read(const void * weights,int idx) {
    constexpr bool s3=std::is_same_v<T,d::block_iq3_s>, x3=std::is_same_v<T,d::block_iq3_xxs>;
    constexpr bool s2=std::is_same_v<T,d::block_iq2_s>, xs=std::is_same_v<T,d::block_iq2_xs>;
    const U * tile=static_cast<const U *>(weights)+(idx>>8)*(32*sizeof(T)/4);
    const int i=idx&255;
    U lo,hi;
    if constexpr(paired) {
        const uint2 v=reinterpret_cast<const uint2 *>(tile)[i];
        lo=v.x;hi=v.y;
    } else {lo=tile[i];hi=tile[i+256];}
    const U aux=s3||x3 ? tile[i+512] : hi;
    const auto * p=reinterpret_cast<const uint8_t *>(tile+(s3||x3 ? 768 : 512));
    int h=0,scale=0;
    if constexpr(s3||s2){h=p[i];p+=256;}
    if constexpr(s3){scale=(p[i/2]>>((i&1)*4))&15;p+=128;}
    if constexpr(s2||xs){scale=p[i];p+=256;}
    const float d0=d::fp16(reinterpret_cast<const uint16_t *>(p)[i/8]);
    return {{lo,hi,aux,U(h),0.f,0.f},d0,scale};
}
template<class T>
static __device__ __forceinline__ float term(Group q,float dx,int a,int b) {
    int s=a+b;
    if constexpr(std::is_same_v<T,d::block_iq3_s>)s*=1+2*q.sc;
    else if constexpr(std::is_same_v<T,d::block_iq3_xxs>)s=(s*int(q.w.aux>>28)+s/2)/2;
    else if constexpr(std::is_same_v<T,d::block_iq2_xxs>)s=(s*int((q.w.aux>>27)|1u))/8;
    else s=(a*(q.sc&15)+b*(q.sc>>4)+s/2)/4;
    return (q.d0*dx)*s;
}
template<class Codec> struct Access {
    static constexpr int words=1;
    static constexpr bool paired=false;
};
struct Original {
    template<class T>
    static __device__ __forceinline__ d::HBytes bytes(d::HWords w,int j) {
        return d::hmma_bytes<T>(w,j);
    }
};
template<class T,int K,int P,int threads=cta,class Codec=Original>
static __device__ __forceinline__ void rows(
    const void * weights,const void * gate,const U * x,const int * ids,float * out,const int * work,Codec codec={}) {
    constexpr int G=K/32,M=K==2048 ? 512 : 2048,width=K==2048 ? 32 : 16;
    constexpr bool fused=K==2048;
    constexpr int V=Access<Codec>::words;
    constexpr bool paired=Access<Codec>::paired;
    const int size=threads ? threads : int(blockDim.x);
    const int lane=threadIdx.x%width,row=blockIdx.x*(size/width)+threadIdx.x/width;
    const int e=ids[work[0]];
    float u[P]={},a[P]={};
    if(unsigned(e)<256u) {
        const int base=e*32768+row*G;
        const U * act[P];
#pragma unroll
        for(int p=0;p<P;++p) {
            int slot=work[p];
            if constexpr(P>2)slot=slot<0 ? 0 : slot;
            act[p]=x+(fused ? slot/8 : slot)*(G*9);
        }
#pragma unroll
        for(int i=lane;i<G;i+=width) {
            const auto w=read<T,paired>(weights,base+i);
            Group g;
            if constexpr(fused)g=read<T,paired>(gate,base+i);
            int ul[P]={},uh[P]={},al[P]={},ah[P]={};
#pragma unroll
            for(int j=0;j<4;++j) {
                auto b=codec.template bytes<T>(w.w,j);
                d::HBytes c;
                if constexpr(fused)c=codec.template bytes<T>(g.w,j);
#pragma unroll
                for(int p=0;p<P;++p) {
                    int l,h;
                    if constexpr(V==1) {
                        l=int(act[p][i+2*j*G]);h=int(act[p][i+(2*j+1)*G]);
                    } else if constexpr(V==2) {
                        const int2 v=reinterpret_cast<const int2 *>(act[p])[i+j*G];
                        l=v.x;h=v.y;
                    } else {
                        const int4 v=reinterpret_cast<const int4 *>(act[p])[i+(j>>1)*G];
                        l=(j&1) ? v.z : v.x;h=(j&1) ? v.w : v.y;
                    }
                    int & x0=j<2 ? ul[p] : uh[p];
                    x0=__dp4a(int(b.hi),h,__dp4a(int(b.lo),l,x0));
                    if constexpr(fused) {
                        int & x1=j<2 ? al[p] : ah[p];
                        x1=__dp4a(int(c.hi),h,__dp4a(int(c.lo),l,x1));
                    }
                }
            }
#pragma unroll
            for(int p=0;p<P;++p) {
                const float dx=__uint_as_float(act[p][i+8*G]);
                u[p]+=term<T>(w,dx,ul[p],uh[p]);
                if constexpr(fused)a[p]+=term<T>(g,dx,al[p],ah[p]);
            }
        }
#pragma unroll
        for(int p=0;p<P;++p) {
            u[p]=d::reduce<width>(u[p]);
            if constexpr(fused)a[p]=d::reduce<width>(a[p]);
        }
    }
    if(!lane) {
#pragma unroll
        for(int p=0;p<P;++p)if(work[p]>=0) {
            if constexpr(fused)u[p]=d::silu_mul(a[p],u[p]);
            out[work[p]*M+row]=u[p];
        }
    }
}
template<class T,int K,int P,class Codec=Original,bool exact3=false>
static __global__ __launch_bounds__(cta) void grouped(
    const void * weights,const void * gate,const U * x,const int * ids,float * out,const int * queue) {
    for(int i=blockIdx.y;i<queue[0];i+=gridDim.y) {
        const int * w=queue+1+i*P;
        if(w[1]<0)rows<T,K,1,cta,Codec>(weights,gate,x,ids,out,w);
        else if constexpr(P==4) {
            if(w[2]<0)rows<T,K,2,cta,Codec>(weights,gate,x,ids,out,w);
            else if constexpr(exact3) {
                if(w[3]<0)rows<T,K,3,cta,Codec>(weights,gate,x,ids,out,w);
                else rows<T,K,4,cta,Codec>(weights,gate,x,ids,out,w);
            } else rows<T,K,4,cta,Codec>(weights,gate,x,ids,out,w);
        } else rows<T,K,2,cta,Codec>(weights,gate,x,ids,out,w);
    }
}
template<int K,int P,class Codec=Original,bool exact3=false>
static inline void dispatch(cudaStream_t s,int y,int t,const void * weights,const void * gate,
                            const U * x,const int * ids,float * out,const int * queue) {
    const dim3 grid((K==2048 ? 512*32 : 2048*16)/cta,y);
#define VFE_STRIPE(N,T) case N: grouped<d::T,K,P,Codec,exact3><<<grid,cta,0,s>>>(weights,gate,x,ids,out,queue);break
    switch(t) {
        VFE_STRIPE(2016,block_iq2_xxs);
        VFE_STRIPE(2017,block_iq2_xs);
        VFE_STRIPE(2018,block_iq3_xxs);
        VFE_STRIPE(2021,block_iq3_s);
        VFE_STRIPE(2022,block_iq2_s);
        default:d::invalid("striped compact type");
    }
#undef VFE_STRIPE
}
template<int P>
static __global__ void schedule(const int * ids,int slots,int * q) {
    d::make_queue<P>(ids,slots,q);
}
template<int P,class Codec=Original,bool exact3=false>
static inline void run(cudaStream_t s,int n,const float * x,const int * ids,
    const void * gate,const void * up,int tu,const void * down,int td,float * out,void * scratch,int span) {
    auto * q=static_cast<U *>(scratch);
    auto * queue=reinterpret_cast<int *>(q+n*8*16*9);
    const int y=span==0 ? n*8/P : span==1 ? n*4 : n*8;
    stripe<64,Access<Codec>::words><<<n*8,256,0,s>>>(x,q);
    schedule<P><<<1,256,0,s>>>(ids,n*8,queue);
    dispatch<2048,P,Codec,exact3>(s,y,tu,up,gate,q,ids,out,queue);
    stripe<16,Access<Codec>::words><<<n*16,256,0,s>>>(out,q);
    dispatch<512,P,Codec,exact3>(s,y,td,down,nullptr,q,ids,out,queue);
}
static inline bool compact(int t) {return t==2016 || t==2017 || t==2018 || t==2021 || t==2022;}
static inline bool try_run(cudaStream_t s,int n,const float * x,const int * ids,
    const void * gate,int tg,const void * up,int tu,const void * down,int td,float * out,void * scratch,int mode) {
    if(n<d::group_min || n>16 || tg!=tu || !compact(tu) || !compact(td))return false;
    if(mode>=4)run<2>(s,n,x,ids,gate,up,tu,down,td,out,scratch,mode-4);
    else run<4>(s,n,x,ids,gate,up,tu,down,td,out,scratch,mode-1);
    return true;
}
} } // namespace vfexpert::solo
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

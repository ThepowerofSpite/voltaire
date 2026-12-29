#pragma once
#include "../tp.cuh"
#ifdef VFE_DP_SCATTER
#include "butterfly.cuh"
#endif
#if !defined(VFEXPERT_DIRECT2) || !defined(VFEXPERT_DIRECT3) || !defined(VFEXPERT_TPDIRECT) || !defined(VFEXPERT_TAILS)
#error "TP stripe requires TP2 direct IQ2 and IQ3 with tails"
#endif
namespace vfexpert { namespace tpstripe {
namespace d=::vfexpert::detail;
using U=uint32_t;
static_assert(d::group_factor==8 && d::small_factor==4 && d::group_min==4);
static_assert(d::threads==128 && sizeof(d::Q8)==36);
constexpr int s3=direct_iq3_s,x3=direct_iq3_xxs,x2=direct_iq2,q4_s=compact_q4_k,iq4_s=23;
constexpr bool accepts(int t) {return t==s3 || t==x3 || t==x2 || t==q4_s || t==iq4_s;}

// The activation scale was already rounded through FP16 by the original
// Q8 quantizer. These 13 unused low bits hold sum(q), bounded by 4064.
template<int G,bool correction>
static __global__ void prepare(const float * src,U * dst) {
    __shared__ U words[8][9];
    const int t=threadIdx.x,lane=t&31,warp=t>>5;
    const float a=src[blockIdx.x*256+t];
    float mx=fabsf(a);
#pragma unroll
    for(int k=16;k;k>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,k));
    const float scale=mx/127.f;
    U code=mx==0.f ? 0u : U(int(roundf(a/scale)))&255u;
    code|=__shfl_down_sync(0xffffffffu,code,1)<<8;
    code|=__shfl_down_sync(0xffffffffu,code,2)<<16;
    int sum=0;
    if constexpr(correction) {
        sum=__dp4a(0x01010101,int(code),0);
#pragma unroll
        for(int k=4;k<=16;k*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,k);
    }
    if(!(lane&3))words[warp][lane>>2]=code;
    if(lane==0)words[warp][8]=__float_as_uint(__half2float(__float2half_rn(scale)))|(U(sum)&8191u);
    __syncthreads();
    if(t<72) {
        const int row=blockIdx.x/(G/8),g=(blockIdx.x%(G/8))*8+(t&7);
        dst[row*(9*G)+(t>>3)*G+g]=words[t&7][t>>3];
    }
}
struct Group {U q[4];float d,dmin;int sc,mn;};
template<int T>
static __device__ __forceinline__ Group read(const void * src,int i) {
    const int b=i/8,g=i&7;
    if constexpr(T==iq4_s) {
        const auto & blk=static_cast<const d::block_iq4_xs *>(src)[b];
        const uint2 hdr=*reinterpret_cast<const uint2 *>(&blk);
        const uint16_t d_bits=uint16_t(hdr.x);
        const uint16_t sh=uint16_t(hdr.x>>16);
        const int ls=int((hdr.y>>(4*g))&15u)|int(((sh>>(2*g))&3u)<<4);
        const uint2 * q=reinterpret_cast<const uint2 *>(blk.qs+16*g);
        const uint2 q0=q[0],q1=q[1];
        return {{q0.x,q0.y,q1.x,q1.y},d::fp16(d_bits),0.f,ls-32,0};
    } else if constexpr(T==q4_s) {
        const U * tile=static_cast<const U *>(src)+(b>>5)*d::q4_words<false>;
        const int idx=(b&31)*8+g;
        const auto & v=reinterpret_cast<const d::Nibbles *>(tile)[idx];
        const auto * p=reinterpret_cast<const uint8_t *>(tile+1024);
        const U pair=p[idx]|(((p[256+idx/2]>>((g&1)*4))&15u)<<8);
        const U dm=tile[d::q4_words<false>-32+(b&31)];
        return {{v.v[0],v.v[1],v.v[2],v.v[3]},d::fp16(uint16_t(dm)),d::fp16(uint16_t(dm>>16)),int(pair&63u),int(pair>>6)};
    } else if constexpr(T==x2) {
        const auto v=static_cast<const d::IQ2N *>(src)[i];
        const auto * aux=reinterpret_cast<const d::IQ2Aux *>(static_cast<const uint8_t *>(src)+d::aux2_offset/2);
        const U last=((v.a>>3)&0x11111111u)|((v.b>>2)&0x22222222u)|((v.c>>1)&0x44444444u);
        return {{v.a,v.b,v.c,last},d::fp16(aux[b].d),0.f,aux[b].scales[g],0};
    } else {
        const auto v=static_cast<const d::Nibbles *>(src)[i];
        const auto * aux=reinterpret_cast<const d::Aux *>(static_cast<const uint8_t *>(src)+d::aux_offset/2);
        int scale=(aux[b].scales[g>>1]>>((g&1)*4))&15;
        if constexpr(T==s3)scale=1+2*scale;
        return {{v.v[0],v.v[1],v.v[2],v.v[3]},d::fp16(aux[b].d),0.f,scale,0};
    }
}
struct Pair {int a,b;};
template<int T,bool correction>
static __device__ __forceinline__ Pair get(U v) {
    if constexpr(T==iq4_s)return {int(d::iq4_lut(v)),int(d::iq4_lut(v>>4))};
    else if constexpr(T==q4_s)return {int(v&0x0f0f0f0fu),int((v>>4)&0x0f0f0f0fu)};
    else if constexpr(T==x2)return {int(d::iq2_lookup(v)),int(d::iq2_lookup(v>>16))};
    else if constexpr(T==x3)return {int(d::xxs_lut(v)),int(d::xxs_lut(v>>16))};
    else {
        const U a=v&0x0f0f0f0fu,b=(v>>4)&0x0f0f0f0fu;
        if constexpr(correction)return {int(a),int(b)};
        return {int((a*2+0x71717171u)^0x80808080u),int((b*2+0x71717171u)^0x80808080u)};
    }
}
template<int T,bool correction>
static __device__ __forceinline__ float term(const Group & v,U tag,int a,int b) {
    if constexpr(T==q4_s) {
        const int sum=int(tag<<19)>>19;
        const float xd=__uint_as_float(tag&~8191u);
        return v.d*(xd*(v.sc*(a+b))) - v.dmin*(xd*(v.mn*sum));
    } else if constexpr(T==iq4_s) {
        return (v.d*__uint_as_float(tag))*(v.sc*(a+b));
    }
    int score=a+b;
    if constexpr(T==s3) {
        if constexpr(correction) {
            const int sum=int(tag<<19)>>19;
            score=2*score-15*sum;
            tag&=~8191u;
        }
        score*=v.sc;
    } else if constexpr(T==x3)score=(score*v.sc+score/2)/2;
    else score=(a*(v.sc&15)+b*(v.sc>>4)+score/2)/4;
    return (v.d*__uint_as_float(tag))*score;
}
template<int T,int K,int P,bool correction>
static __device__ __forceinline__ void rows(const void * weights,const void * gate,const U * x,
                                            const int * ids,float * dst,const int * work) {
    constexpr int G=K/32,width=K==2048 ? 32 : 8,M=K==2048 ? 256 : 2048;
    constexpr bool fused=K==2048;
    const int lane=threadIdx.x%width,row=blockIdx.x*(d::threads/width)+threadIdx.x/width;
    const int e=ids[work[0]];
    float a[P]={},u[P]={};
    if(unsigned(e)<256u) {
        const int base=e*16384+row*G;
        const U * input[P];
#pragma unroll
        for(int p=0;p<P;++p) {
            int slot=work[p];
            if constexpr(P>4)slot=slot<0 ? 0 : slot;
            input[p]=x+(fused ? slot/8 : slot)*(9*G);
        }
#pragma unroll
        for(int i=lane;i<G;i+=width) {
            const auto v=read<T>(weights,base+i);
            Group w;
            if constexpr(fused)w=read<T>(gate,base+i);
            int ul[P]={},uh[P]={},al[P]={},ah[P]={};
#pragma unroll
            for(int j=0;j<4;++j) {
                auto l=get<T,correction>(v.q[j]);
                Pair h;
                if constexpr(fused)h=get<T,correction>(w.q[j]);
#pragma unroll
                for(int p=0;p<P;++p) {
                    const int x0=int(input[p][i+(T==iq4_s ? j : 2*j)*G]);
                    const int x1=int(input[p][i+(T==iq4_s ? j+4 : 2*j+1)*G]);
                    int &z=j<2 ? ul[p] : uh[p];
                    z=__dp4a(l.b,x1,__dp4a(l.a,x0,z));
                    if constexpr(fused) {
                        int &y=j<2 ? al[p] : ah[p];
                        y=__dp4a(h.b,x1,__dp4a(h.a,x0,y));
                    }
                }
            }
#pragma unroll
            for(int p=0;p<P;++p) {
                const U t=input[p][8*G+i];
                u[p]+=term<T,correction>(v,t,ul[p],uh[p]);
                if constexpr(fused)a[p]+=term<T,correction>(w,t,al[p],ah[p]);
            }
        }
#ifdef VFE_DP_SCATTER
        ::vfexpert::butterfly::finish<width,M,fused>(u,a,row,work,dst);
        return;
#endif
#pragma unroll
        for(int p=0;p<P;++p) {
            u[p]=d::reduce<width>(u[p]);
            if constexpr(fused)a[p]=d::reduce<width>(a[p]);
        }
    }
    if(lane==0) {
#pragma unroll
        for(int p=0;p<P;++p) {
            if constexpr(fused)u[p]=d::silu_mul(a[p],u[p]);
            if constexpr(P>4) { if(work[p]>=0)dst[work[p]*M+row]=u[p]; }
            else dst[work[p]*M+row]=u[p];
        }
    }
}
template<int T,int K,bool correction>
static __global__ __launch_bounds__(128) void project(const void * w,const void * gate,const U * x,
                                    const int * ids,float * dst,const int * queue) {
    for(int j=blockIdx.y;j<queue[0];j+=gridDim.y) {
        const int * work=queue+1+j*4;
        if(work[1]<0)rows<T,K,1,correction>(w,gate,x,ids,dst,work);
        else if(work[2]<0)rows<T,K,2,correction>(w,gate,x,ids,dst,work);
        else if(work[3]<0)rows<T,K,3,correction>(w,gate,x,ids,dst,work);
        else rows<T,K,4,correction>(w,gate,x,ids,dst,work);
    }
}
template<int K>
inline void dispatch(cudaStream_t s,int y,int type,bool correction,const void * w,const void * gate,
                     const U * x,const int * ids,float * dst,const int * queue) {
    dim3 grid(K==2048 ? 64 : 128,y);
#define VFE_TPS(T,C) project<T,K,C><<<grid,128,0,s>>>(w,gate,x,ids,dst,queue)
    if(type==s3) {
        if(correction)VFE_TPS(s3,true);
        else VFE_TPS(s3,false);
    } else if(type==x3)VFE_TPS(x3,false);
    else if(type==iq4_s)VFE_TPS(iq4_s,false);
    else if(type==q4_s)VFE_TPS(q4_s,true);
    else VFE_TPS(x2,false);
#undef VFE_TPS
}
static __global__ void schedule(const int * ids,int slots,int * queue) {
    d::make_queue<4>(ids,slots,queue);
}
inline void launch(cudaStream_t stream,int n,const float * x,const int * ids,const void * gate,int tg,
                   const void * up,int tu,const void * down,int td,float * out,void * scratch,int mode) {
    if(!mode || n<4 || n>32 || tg!=tu || !accepts(tu) || !accepts(td)) {
        ::vfexpert::tplaunch(stream,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    auto * q=static_cast<U *>(scratch);
    auto * jobs=reinterpret_cast<int *>(q+n*64*9);
    const bool correction=mode!=2;
    const int y=n*(mode==3 ? 4 : mode==4 ? 8 : 2);
    if(mode==6 && n<=16)d::quantize<false><<<n*8,256,0,stream>>>(x,nullptr,reinterpret_cast<d::Q8 *>(q));
    else if(correction && tu==s3)prepare<64,true><<<n*8,256,0,stream>>>(x,q);
    else prepare<64,false><<<n*8,256,0,stream>>>(x,q);
    schedule<<<1,256,0,stream>>>(ids,n*8,jobs);
    if(mode==6 && n<=16)d::tp_dispatch<2048,true>(stream,n,tu,up,gate,reinterpret_cast<d::Q8 *>(q),ids,out,jobs);
    else dispatch<2048>(stream,y,tu,correction,up,gate,q,ids,out,jobs);
    if(mode==5 && n<=16) {
        d::quantize<false><<<n*8,256,0,stream>>>(out,nullptr,reinterpret_cast<d::Q8 *>(q));
        d::tp_dispatch<256,false>(stream,n,td,down,nullptr,reinterpret_cast<d::Q8 *>(q),ids,out,jobs);
    } else {
        if(correction && td==s3)prepare<8,true><<<n*8,256,0,stream>>>(out,q);
        else prepare<8,false><<<n*8,256,0,stream>>>(out,q);
        dispatch<256>(stream,y,td,correction,down,nullptr,q,ids,out,jobs);
    }
}
} } // namespace vfexpert::tpstripe
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

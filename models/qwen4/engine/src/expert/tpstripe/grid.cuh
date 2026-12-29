#pragma once
// TP2 counterpart of the single-device staged magnitude table.
// The compact side is the reindexed layout. Route queue and activation
// byte budgets are unchanged. Every launch uses P=4 here.
#include "direct.cuh"
#include "../solo/stage.cuh"
#if !defined(VFEXPERT_SOLO_REINDEX) && !defined(VFE_MASK3_BUILD)
#error "TP grid requires the reindexed compact words"
#endif
namespace vfexpert { namespace tpgrid {
namespace d=::vfexpert::detail;
namespace s=::vfexpert::solo;
namespace t=::vfexpert::tpstripe;
using U=uint32_t;
template<class T,int K,int P,class Codec>
static __device__ __forceinline__ void section(const void * weights,const void * gate,const U * x,
                                      const int * ids,float * dst,const int * work,Codec codec) {
    constexpr int G=K/32,M=K==2048?256:2048,width=K==2048?32:8;
    constexpr bool fused=K==2048;
    int lane=threadIdx.x%width,row=blockIdx.x*(128/width)+threadIdx.x/width;
    int e=ids[work[0]];
    float u[P]={},a[P]={};
    if(unsigned(e)<256u) {
        int base=e*16384+row*G;
        const U * act[P];
#pragma unroll
        for(int p=0;p<P;++p) {
            int slot=work[p];
            if constexpr(P>4)slot=slot<0?0:slot;
            act[p]=x+(fused?slot/8:slot)*(9*G);
        }
#pragma unroll
        for(int i=lane;i<G;i+=width) {
            auto up=s::read<T>(weights,base+i);
            s::Group g;
            if constexpr(fused)g=s::read<T>(gate,base+i);
            int ul[P]={},uh[P]={},al[P]={},ah[P]={};
#pragma unroll
            for(int j=0;j<4;++j) {
                auto v=codec.template bytes<T>(up.w,j);
                d::HBytes w;
                if constexpr(fused)w=codec.template bytes<T>(g.w,j);
#pragma unroll
                for(int p=0;p<P;++p) {
                    int x0=int(act[p][i+2*j*G]),x1=int(act[p][i+(2*j+1)*G]);
                    int &z=j<2 ? ul[p] : uh[p];
                    z=__dp4a(int(v.hi),x1,__dp4a(int(v.lo),x0,z));
                    if constexpr(fused) {
                        int &y=j<2 ? al[p] : ah[p];
                        y=__dp4a(int(w.hi),x1,__dp4a(int(w.lo),x0,y));
                    }
                }
            }
#pragma unroll
            for(int p=0;p<P;++p) {
                float dx=__uint_as_float(act[p][i+8*G]);
                u[p]+=s::term<T>(up,dx,ul[p],uh[p]);
                if constexpr(fused)a[p]+=s::term<T>(g,dx,al[p],ah[p]);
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
    if(!lane) {
#pragma unroll
        for(int p=0;p<P;++p) {
            if constexpr(fused)u[p]=d::silu_mul(a[p],u[p]);
            if constexpr(P>4){if(work[p]>=0)dst[work[p]*M+row]=u[p];}
            else dst[work[p]*M+row]=u[p];
        }
    }
}
#ifdef VFEXPERT_SOLO_REINDEX
template<class T,int K>
static __global__ __launch_bounds__(128) void apply(const void * w,const void * gate,const U * x,
                                      const int * ids,float * out,const int * queue) {
    using C=s::stage::Grid<T>;
    __shared__ typename C::Value tile[C::count];
    int count=queue[0];
    if(blockIdx.y>=unsigned(count))return;
#pragma unroll
    for(int i=0;i<C::count;i+=128)tile[threadIdx.x+i]=C::entry(threadIdx.x+i);
    __syncthreads();
    const C codec{tile};
    for(int i=blockIdx.y;i<count;i+=gridDim.y) {
        const int * job=queue+1+i*4;
        if(job[1]<0)section<T,K,1>(w,gate,x,ids,out,job,codec);
        else if(job[2]<0)section<T,K,2>(w,gate,x,ids,out,job,codec);
        else if(job[3]<0)section<T,K,3>(w,gate,x,ids,out,job,codec);
        else section<T,K,4>(w,gate,x,ids,out,job,codec);
    }
}
template<int K>
inline void project(cudaStream_t stream,int n,int y,int type,const void * w,const void * gate,
                    const U * x,const int * ids,float * out,const int * queue) {
    if(!s::compact(type)) {
        d::tp_dispatch<K,K==2048>(stream,n,type,w,gate,reinterpret_cast<const d::Q8 *>(x),ids,out,queue);
        return;
    }
    dim3 grid(K==2048?64:128,y);
#define VF_TPG(N,T) case N:apply<d::T,K><<<grid,128,0,stream>>>(w,gate,x,ids,out,queue);break
    switch(type) {
        VF_TPG(2016,block_iq2_xxs);VF_TPG(2017,block_iq2_xs);
        VF_TPG(2018,block_iq3_xxs);VF_TPG(2021,block_iq3_s);
        VF_TPG(2022,block_iq2_s);
        default:d::invalid("TP2 compact grid tag");
    }
#undef VF_TPG
}
inline void launch(cudaStream_t stream,int n,const float * x,const int * ids,
                   const void * gate,int tg,const void * up,int tu,const void * down,int td,
                   float * out,void * scratch,int y) {
    if(n<4 || n>16 || tg!=tu || (!s::compact(tu) && !s::compact(td))) {
        ::vfexpert::tplaunch(stream,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    auto * q=static_cast<U *>(scratch);
    auto * jobs=reinterpret_cast<int *>(q+n*64*9);
    if(s::compact(tu))t::prepare<64,false><<<n*8,256,0,stream>>>(x,q);
    else d::quantize<false><<<n*8,256,0,stream>>>(x,nullptr,reinterpret_cast<d::Q8 *>(q));
    t::schedule<<<1,256,0,stream>>>(ids,8*n,jobs);
    project<2048>(stream,n,y,tu,up,gate,q,ids,out,jobs);
    if(s::compact(td))t::prepare<8,false><<<n*8,256,0,stream>>>(out,q);
    else d::quantize<false><<<n*8,256,0,stream>>>(out,nullptr,reinterpret_cast<d::Q8 *>(q));
    project<256>(stream,n,y,td,down,nullptr,q,ids,out,jobs);
}
#endif
} } // namespace vfexpert::tpgrid
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

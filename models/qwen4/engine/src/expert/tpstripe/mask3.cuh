#pragma once
// TP2 prepack mask 3 retains compact IQ2, direct IQ3, raw IQ1_M. The
// original compact layout is used unless SOLO_REINDEX was requested.
#define VFE_MASK3_BUILD
#include "grid.cuh"
#undef VFE_MASK3_BUILD
namespace vfexpert { namespace mask3 {
namespace d=::vfexpert::detail;
namespace s=::vfexpert::solo;
namespace t=::vfexpert::tpstripe;
namespace g=::vfexpert::tpgrid;
using U=uint32_t;
constexpr int history_words=1;
inline size_t scratch_bytes(int n){return tp_scratch_bytes(n);}
constexpr bool iq2(int t){return t==2016 || t==2017 || t==2022;}
constexpr bool iq3(int t){return t==direct_iq3_s || t==direct_iq3_xxs;}
template<class T> struct Original {
    const uint64_t * p;
    template<class Raw> __device__ __forceinline__ d::HBytes bytes(d::HWords w,int j)const {
        static_assert(std::is_same_v<Raw,T>);
        U index,signs;
        if constexpr(std::is_same_v<T,d::block_iq2_s>) {
            index=((w.lo>>(8*j))&255u)|(((w.h>>(2*j))&3u)<<8);
            signs=w.aux>>(8*j);
        } else if constexpr(std::is_same_v<T,d::block_iq2_xxs>) {
            index=(w.lo>>(8*j))&255u;
            signs=d::parity_byte(w.aux>>(7*j));
        } else {
            U pair=(j<2?w.lo:w.hi)>>(16*(j&1));
            index=pair&511u;
            signs=d::parity_byte(pair>>9);
        }
        auto v=p[index];
        return {d::signed4<false>(U(v),signs),d::signed4<false>(U(v>>32),signs>>4)};
    }
};
template<class T,int K>
static __global__ __launch_bounds__(128) void compact(const void* w,const void* gate,const U* x,
                                                     const int* ids,float* out,const int* q) {
    using C=s::stage::Grid<T>;
    __shared__ uint64_t tile[C::count];
    const int count=q[0];
    if(blockIdx.y>=unsigned(count))return;
#pragma unroll
    for(int i=0;i<C::count;i+=128)tile[threadIdx.x+i]=C::entry(threadIdx.x+i);
    __syncthreads();
#ifdef VFEXPERT_SOLO_REINDEX
    const C codec{tile};
#else
    const Original<T> codec{tile};
#endif
    for(int i=blockIdx.y;i<count;i+=gridDim.y) {
        const int *job=q+1+4*i;
        if(job[1]<0)g::section<T,K,1>(w,gate,x,ids,out,job,codec);
        else if(job[2]<0)g::section<T,K,2>(w,gate,x,ids,out,job,codec);
        else if(job[3]<0)g::section<T,K,3>(w,gate,x,ids,out,job,codec);
        else g::section<T,K,4>(w,gate,x,ids,out,job,codec);
    }
}
template<int K>
inline void stage(cudaStream_t stream,int y,int type,const void* w,const void* gate,const U* x,
                  const int* ids,float* out,const int* q) {
    const dim3 grid(K==2048?64:128,y);
#define VFE_M3(T) compact<d::T,K><<<grid,128,0,stream>>>(w,gate,x,ids,out,q)
    switch(type) {
        case 2016:VFE_M3(block_iq2_xxs);break;
        case 2017:VFE_M3(block_iq2_xs);break;
        case 2022:VFE_M3(block_iq2_s);break;
        default:d::invalid("mask3 compact");
    }
#undef VFE_M3
}
template<int K>
inline void original(cudaStream_t stream,int y,int type,const void* w,const void* gate,const U* x,
                    const int* ids,float* out,const int* q) {
    const dim3 grid(K==2048?64:128,y);
    auto a=reinterpret_cast<const d::Q8 *>(x);
#define VFE_M3(T) d::grouped<T,K,K==2048,4,2><<<grid,128,0,stream>>>(w,gate,a,ids,out,q)
    switch(type) {
        case 2016:VFE_M3(d::Compact<d::block_iq2_xxs>);break;
        case 2017:VFE_M3(d::Compact<d::block_iq2_xs>);break;
        case 2022:VFE_M3(d::Compact<d::block_iq2_s>);break;
        case direct_iq3_s:VFE_M3(d::Direct);break;
        case direct_iq3_xxs:VFE_M3(d::IQ3XXSDirect);break;
        default:d::invalid("mask3 original");
    }
#undef VFE_M3
}
template<int K>
inline void phase(cudaStream_t stream,int n,int type,const void* w,const void* gate,const float* src,
                  U* x,const int* ids,float* out,int* q,int mode) {
    const bool is2=iq2(type);
    const bool old=mode==1 || (mode==2&&is2) || (mode==3&&!is2) ||
                   (mode==10&&K==256) || (mode==11&&K==2048);
    const int y=is2?(mode==4?16:mode==6||mode==9?64:mode==7?2*n:32):
                    (mode==4?16:mode==5?32:mode==6?64:2*n);
    if(old)d::quantize<false><<<n*8,256,0,stream>>>(src,nullptr,reinterpret_cast<d::Q8 *>(x));
    else if(type==direct_iq3_s)t::prepare<K/32,true><<<n*8,256,0,stream>>>(src,x);
    else t::prepare<K/32,false><<<n*8,256,0,stream>>>(src,x);
    if constexpr(K==2048)t::schedule<<<1,256,0,stream>>>(ids,8*n,q);
    if(old)original<K>(stream,n*2,type,w,gate,x,ids,out,q);
    else if(is2)stage<K>(stream,y,type,w,gate,x,ids,out,q);
    else t::dispatch<K>(stream,y,type,true,w,gate,x,ids,out,q);
}
inline void launch(cudaStream_t stream,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,int mode,
                   int* =nullptr) {
    if(!mode || n<4 || n>=128 || tg!=tu || (!iq2(tu)&&!iq3(tu)) || (!iq2(td)&&!iq3(td))) {
        tplaunch(stream,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch||mode<1||mode>11)
        d::invalid("mask3 launch arguments");
    auto a=static_cast<U *>(scratch);
    auto q=reinterpret_cast<int *>(a+n*64*9);
    phase<2048>(stream,n,tu,up,gate,x,a,ids,out,q,mode);
    phase<256>(stream,n,td,down,nullptr,out,a,ids,out,q,mode);
}
} } // namespace vfexpert::mask3
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

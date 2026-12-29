#pragma once
// Uniform width sixteen plus optional short tails and lane reduce-scatter.
// All dispatches use the production activation layout.
#include "local.cuh"
namespace vfexpert { namespace exchange {
namespace d=::vfexpert::detail;
namespace m=::vfexpert::local;
constexpr int history_words=1;
inline size_t scratch_bytes(int n){return tp_scratch_bytes(n);}
template<class T,int K,bool Scatter,bool Tails>
static __global__ __launch_bounds__(128) void rows(const void *w,const void* g,const __half *x,
                            const int *ids,const int* q,void* dst) {
    if(int(blockIdx.y)>=q[0])return;
    const int* work=q+1+16*blockIdx.y;
    if constexpr(Tails) {
        if(work[8]<0) {m::tile<T,K,8,false,Scatter>(w,g,x,ids,work,dst,blockIdx.x);return;}
    }
    m::tile<T,K,16,false,Scatter>(w,g,x,ids,work,dst,blockIdx.x);
}
template<class T,int K>
inline void call(cudaStream_t s,int n,const void* w,const void* g,const __half* x,const int* ids,
                 const int* q,void* dst,int mode) {
    const dim3 grid(K==2048?8:32,d::hmma_jobs(n));
    const bool scatter=mode==2 || mode==5 || (mode==3 && K==2048) || (mode==4 && K==256);
#define VFE_EX(S,Tail) rows<T,K,S,Tail><<<grid,128,0,s>>>(w,g,x,ids,q,dst)
    if(scatter) {
        if(mode==5)VFE_EX(true,true);
        else VFE_EX(true,false);
    } else {
        if(mode==6)VFE_EX(false,true);
        else VFE_EX(false,false);
    }
#undef VFE_EX
}
template<int K>
inline void dispatch(cudaStream_t s,int n,int type,const void* w,const void* g,const __half* x,
                     const int* ids,const int* q,void* dst,int mode) {
#define VFE_SUB(T) call<d::T,K>(s,n,w,g,x,ids,q,dst,mode)
    switch(type) {
        case direct_iq3_s:VFE_SUB(Direct);break;
        case direct_iq3_xxs:VFE_SUB(IQ3XXSDirect);break;
        case direct_iq2:VFE_SUB(IQ2Direct);break;
        default:d::invalid("exchange direct TP2 type");
    }
#undef VFE_SUB
}
inline void launch(cudaStream_t s,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,
                   int mode,int* =nullptr) {
    if(!mode || n<128 || n>max_tokens || tg!=tu || !m::eligible(tu) || !m::eligible(td) ||
       ((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u)) {
        tplaunch(s,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch||mode<1||mode>6)
        d::invalid("TP2 exchange arguments");
    auto act=reinterpret_cast<__half *>(out);
    auto h=static_cast<__half *>(scratch);
    auto q=reinterpret_cast<int *>(h+n*8*256);
    d::hmma_schedule<<<1,256,0,s>>>(ids,8*n,q);
    d::hmma_input<<<n*2,256,0,s>>>(x,act);
    dispatch<2048>(s,n,tu,up,gate,act,ids,q,h,mode);
    dispatch<256>(s,n,td,down,nullptr,h,ids,q,out,mode);
}
} } // namespace vfexpert::exchange
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

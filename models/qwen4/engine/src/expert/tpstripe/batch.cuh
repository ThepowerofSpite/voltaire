#pragma once
// Mask 3 verification. Keep P8 or P6 jobs and shrink padded tails to the
// smallest available arithmetic section of width 1,2,3,4,6 or 8.
#include "mask3.cuh"
namespace vfexpert { namespace batch {
namespace d=::vfexpert::detail;
namespace s=::vfexpert::solo;
namespace t=::vfexpert::tpstripe;
namespace g=::vfexpert::tpgrid;
namespace m=::vfexpert::mask3;
using U=uint32_t;
constexpr int history_words=1;
inline size_t scratch_bytes(int n){return tp_scratch_bytes(n);}
static __global__ void schedule6(const int* ids,int slots,int* queue) {
    d::make_queue<6>(ids,slots,queue);
}
template<class T,int K>
static __global__ __launch_bounds__(128) void compact(const void* w,const void* gate,const U* x,
                             const int* ids,float* out,const int* q,int p) {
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
    const m::Original<T> codec{tile};
#endif
    for(int i=blockIdx.y;i<count;i+=gridDim.y) {
        const int *job=q+1+p*i;
#define VFE_GO(W) g::section<T,K,W>(w,gate,x,ids,out,job,codec)
        if(job[1]<0)VFE_GO(1);
        else if(job[2]<0)VFE_GO(2);
        else if(job[3]<0)VFE_GO(3);
        else if(job[4]<0)VFE_GO(4);
        else if(p==6||job[6]<0)VFE_GO(6);
        else VFE_GO(8);
#undef VFE_GO
    }
}
template<int T,int K>
static __global__ __launch_bounds__(128) void direct(const void* w,const void* gate,const U* x,
                             const int* ids,float* out,const int* q,int p) {
    for(int i=blockIdx.y;i<q[0];i+=gridDim.y) {
        const int *job=q+1+p*i;
#define VFE_GO(W) t::rows<T,K,W,T==direct_iq3_s||T==compact_q4_k>(w,gate,x,ids,out,job)
        if(job[1]<0)VFE_GO(1);
        else if(job[2]<0)VFE_GO(2);
        else if(job[3]<0)VFE_GO(3);
        else if(job[4]<0)VFE_GO(4);
        else if(p==6||job[6]<0)VFE_GO(6);
        else VFE_GO(8);
#undef VFE_GO
    }
}
inline bool q4_stripe_on() {
    static const bool on = !std::getenv("VF_Q4_STRIPE") || std::atoi(std::getenv("VF_Q4_STRIPE")) != 0;
    return on;
}
inline bool q4_ok(int t) { return q4_stripe_on() && (t==compact_q4_k || t==23); }
template<int K>
inline void phase(cudaStream_t s1,int n,int type,const void* w,const void* gate,const float* src,
                  U* x,const int* ids,float* out,int* q,int mode) {
    const bool is2=m::iq2(type);
    const bool old=(mode==1&&is2)||(mode==2&&!is2)||(mode==6&&K==256)||(mode==7&&K==2048);
    const int p=mode>=8&&mode<=10?6:8;
    const int y=mode==3||mode==8 ? 32 : mode==5||mode==10 ? 2*n : mode==11 ? (is2?32:2*n) : n;
    if(old)d::quantize<false><<<n*8,256,0,s1>>>(src,nullptr,reinterpret_cast<d::Q8 *>(x));
    else if(type==direct_iq3_s||type==compact_q4_k)t::prepare<K/32,true><<<n*8,256,0,s1>>>(src,x);
    else t::prepare<K/32,false><<<n*8,256,0,s1>>>(src,x);
    if constexpr(K==2048){
        if(p==6)schedule6<<<1,256,0,s1>>>(ids,8*n,q);
        else d::schedule<<<1,256,0,s1>>>(ids,8*n,q);
    }
    if(old) {
        d::tp_dispatch<K,K==2048>(s1,n,type,w,gate,reinterpret_cast<const d::Q8 *>(x),ids,out,q);
        return;
    }
    const dim3 grid(K==2048?64:128,y);
#define VFE_COMPACT(T) compact<d::T,K><<<grid,128,0,s1>>>(w,gate,x,ids,out,q,p)
#define VFE_DIRECT(T) direct<T,K><<<grid,128,0,s1>>>(w,gate,x,ids,out,q,p)
    switch(type) {
        case 2016:VFE_COMPACT(block_iq2_xxs);break;
        case 2017:VFE_COMPACT(block_iq2_xs);break;
        case 2022:VFE_COMPACT(block_iq2_s);break;
        case direct_iq3_s:VFE_DIRECT(direct_iq3_s);break;
        case direct_iq3_xxs:VFE_DIRECT(direct_iq3_xxs);break;
        case compact_q4_k:VFE_DIRECT(compact_q4_k);break;
        case 23:VFE_DIRECT(23);break;
        default:d::invalid("batch mask3 weight");
    }
#undef VFE_COMPACT
#undef VFE_DIRECT
}
inline void launch(cudaStream_t stream,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,int mode,
                   int* =nullptr) {
    auto ok=[](int t){return m::iq2(t)||m::iq3(t)||q4_ok(t);};
    if(!mode || n<12 || n>=128 || tg!=tu || !ok(tu) || !ok(td)) {
        tplaunch(stream,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch||mode<1||mode>11)
        d::invalid("batch mask3 arguments");
    auto a=static_cast<U *>(scratch);
    auto q=reinterpret_cast<int *>(a+n*64*9);
    phase<2048>(stream,n,tu,up,gate,x,a,ids,out,q,mode);
    phase<256>(stream,n,td,down,nullptr,out,a,ids,out,q,mode);
}
} } // namespace vfexpert::batch
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

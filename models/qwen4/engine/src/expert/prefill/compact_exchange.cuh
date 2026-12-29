#pragma once
// Exact extension of exchange.cuh to the reindexed compact IQ2 planes
// retained by prepack mask 3. The rest follows combined.cuh mode 2.
#ifndef VFEXPERT_SOLO_REINDEX
#error "Use the reindexed TP2 compact loader for this isolated control"
#endif
#include "combined.cuh"
namespace vfexpert { namespace compact_exchange {
namespace d=::vfexpert::detail;
namespace m=::vfexpert::local;
constexpr int history_words=1;
inline size_t scratch_bytes(int n){return tp_scratch_bytes(n);}
inline bool extra(int t){return t==2016||t==2017||t==2022;}
template<int K>
inline void stage(cudaStream_t s,int n,int type,const void* w,const void* gate,const __half* x,
                  const int* ids,const int* q,void* dst,int mode) {
    if((mode==4&&K==256)||(mode==5&&K==2048)) {
        d::hmma_dispatch<K,2>(s,n,type,w,gate,x,ids,q,dst);
        return;
    }
    if(!extra(type)) {
        exchange::dispatch<K>(s,n,type,w,gate,x,ids,q,dst,5);
        return;
    }
    // The compact type directs hmma_view to the compact storage format.
    // hmma_eight then calls the same signed mapping as the stock loader.
#define VFE_CX(T) exchange::call<d::Compact<d::T>,K>(s,n,w,gate,x,ids,q,dst,mode==3?2:5)
    switch(type) {
      case 2016:VFE_CX(block_iq2_xxs);break;
      case 2017:VFE_CX(block_iq2_xs);break;
      case 2022:VFE_CX(block_iq2_s);break;
      default:d::invalid("compact exchange weight");
    }
#undef VFE_CX
}
inline void launch(cudaStream_t s,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,
                   int mode,int* =nullptr) {
#define VFE_CX_ARGS s,n,x,ids,gate,tg,up,tu,down,td,out,scratch
    if(mode<0||mode>6)d::invalid("compact exchange mode");
    if(!mode||(mode==6&&tg==29)){tplaunch(VFE_CX_ARGS);return;}
    if(mode==1 || n<128 || n>max_tokens || tg!=tu || (!extra(tu)&&!extra(td)) ||
       (!extra(tu)&&!m::eligible(tu)) || (!extra(td)&&!m::eligible(td)) ||
       ((uintptr_t(x)|uintptr_t(out)|uintptr_t(scratch))&15u)) {
        combined::launch(VFE_CX_ARGS,2);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch)d::invalid("compact exchange null");
    auto act=reinterpret_cast<__half *>(out);
    auto h=static_cast<__half *>(scratch);
    auto q=reinterpret_cast<int *>(h+n*8*256);
    d::hmma_schedule<<<1,256,0,s>>>(ids,n*8,q);
    d::hmma_input<<<n*2,256,0,s>>>(x,act);
    stage<2048>(s,n,tu,up,gate,act,ids,q,h,mode);
    stage<256>(s,n,td,down,nullptr,h,ids,q,out,mode);
#undef VFE_CX_ARGS
}
} } // namespace vfexpert::compact_exchange
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

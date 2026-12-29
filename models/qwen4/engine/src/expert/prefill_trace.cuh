#pragma once
// Optional VFP1 capture for deployed TP2 expert kernels. Call immediately
// after tplaunch with the same x, ids, result, auxiliary and weight types.
// No host reads, host callbacks, allocation, synchronization or log output.
#if defined(VF_PREFILL_TRACE) || defined(VF_HARVEST)
#include "tp.cuh"
#if !defined(VFEXPERT_GROUP) || !defined(VFEXPERT_ADAPTIVE) || !defined(VFEXPERT_TAILS) || !defined(VFEXPERT_HMMA)
#error "VFP1 expects adaptive grouped TP2, padded tails and HMMA"
#endif
#ifdef VFEXPERT_HSPLIT
#error "VFP1 targets the deployed hmma_rows geometry, not hmma_thin"
#endif
namespace vfexpert { namespace prefill {
namespace d=::vfexpert::detail;
constexpr int magic=0x56465031;
constexpr int header=24;
static_assert(sizeof(int)==4 && sizeof(float)==4 && sizeof(d::Q8)==36 && d::threads==128);
static_assert(d::small_factor==4 && d::group_factor==8 && d::group_min==4);
static_assert(d::hmma_p==16 && d::hmma_min==128 && max_tokens==512);
// 257 bins (including skip) add <257 rows of padding measured in jobs.
// P<=16 gives <=16*ceil(8n/16)+256*16 words for any grouped path.
// When n is small, each slot can also occupy no more than one job.
constexpr int capacity(int n) {return d::hmma_p*d::hmma_jobs(n);}
constexpr int words(int n) {return header+16*n+capacity(n);}
static_assert(words(512)==16408);
constexpr int matrix(int tag) {
    switch(tag) {
#ifdef VFEXPERT_TPDIRECT
        case direct_iq3_s:
#ifdef VFEXPERT_DIRECT3
        case direct_iq3_xxs:
#endif
            return 2048*(128+int(sizeof(d::Aux)));
#ifdef VFEXPERT_DIRECT2
        case direct_iq2:return 2048*(96+int(sizeof(d::IQ2Aux)));
#endif
#endif
        case 2016:case 16:return 2048*int(sizeof(d::block_iq2_xxs));
        case 2017:case 17:return 2048*int(sizeof(d::block_iq2_xs));
        case 2018:case 18:return 2048*int(sizeof(d::block_iq3_xxs));
        case 2021:case 21:return 2048*int(sizeof(d::block_iq3_s));
        case 2022:case 22:return 2048*int(sizeof(d::block_iq2_s));
        case 29:return 2048*int(sizeof(d::block_iq1_m));
        case 2012:case 12:return 2048*int(sizeof(d::block_q4_k));
        case 13:return 2048*int(sizeof(d::block_q5_k));
        case 14:return 2048*int(sizeof(d::block_q6_k));
        default:return 0;
    }
}
// mode 0 ungrouped TP projection, 1 grouped DP4A, 2 HMMA.
// For mode 0 a virtual single-slot job per assignment is written.
static __global__ void record(int n,const int* ids,const float* weights,const int* q,
        int mode,int p,int y,int cap,int tg,int tu,int td,int bg,int bu,int bd,int* dst) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    const int slots=n*8, jobs=q?q[0]:slots;
    if(t==0) {
        dst[0]=magic;dst[1]=1;dst[2]=n;dst[3]=slots;
        dst[4]=p;dst[5]=jobs;dst[6]=tg;dst[7]=tu;dst[8]=td;
        dst[9]=y;dst[10]=mode==2?8:64;dst[11]=mode==2?32:128;
        dst[12]=d::threads;dst[13]=bg;dst[14]=bu;dst[15]=bd;
        dst[16]=mode;dst[17]=cap;dst[18]=mode==2?32:4;dst[19]=mode==2?64:16;
        dst[20]=d::hmma_min;dst[21]=d::hmma_p;dst[22]=d::group_factor;dst[23]=d::small_factor;
    }
    for(int i=t;i<slots;i+=stride) {
        dst[header+i]=ids[i];
        dst[header+slots+i]=__float_as_int(weights[i]);
    }
    // Reject corrupt lengths in the reader. Never touch unassigned slots.
    const int used=jobs>0 && jobs<=slots && jobs<=cap/p ? jobs*p : 0;
    for(int i=t;i<cap;i+=stride)
        dst[header+2*slots+i]=i<used ? (q?q[1+i]:i) : -1;
}
inline void snapshot(cudaStream_t stream,int n,const float* x,const int* ids,const float* weights,
                     int tg,int tu,int td,const float* result,const void* aux,int* dst) {
    if(!dst)return;
    const int bg=matrix(tg),bu=matrix(tu),bd=matrix(td);
    if(n<1 || n>max_tokens || tg!=tu || !bg || !bu || !bd ||
       !x || !ids || !weights || !result || !aux ||
       ((uintptr_t(x)|uintptr_t(ids)|uintptr_t(weights)|uintptr_t(result)|uintptr_t(aux)|uintptr_t(dst))&3u))
        d::invalid("VFP1 expects aligned TP2 input, matching gate/up and 1..512 rows");
    const bool h=n>=d::hmma_min && d::hmma_type(tu) && d::hmma_type(td) &&
                 !((uintptr_t(x)|uintptr_t(result)|uintptr_t(aux))&15u);
    const int mode=h ? 2 : n>=d::group_min ? 1 : 0;
    const int p=h?d::hmma_p : mode==0?1 : n<=16?d::small_factor:d::group_factor;
    const int y=h?d::hmma_jobs(n):8*n/p;
    const int* q=h?reinterpret_cast<const int*>(static_cast<const __half*>(aux)+n*8*256):
                 mode==1?reinterpret_cast<const int*>(static_cast<const d::Q8*>(aux)+n*64):nullptr;
    record<<<(capacity(n)+255)/256,256,0,stream>>>(n,ids,weights,q,mode,p,y,capacity(n),
                                                  tg,tu,td,bg,bu,bd,dst);
}
} } // namespace vfexpert::prefill
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
// Diagnostic-only TP2 snapshot. Include after tp.cuh and call immediately
// after tplaunch, before another operation reuses ids or the auxiliary buffer.
// The GPU writes a preallocated fixed-size record at replay time. No
// allocation, host readback, pointer logging or stream sync in this helper.
#ifdef VF_TOKEN_TRACE
#include "tp.cuh"
#if !defined(VFEXPERT_GROUP) || !defined(VFEXPERT_TAILS) || !defined(VFEXPERT_ADAPTIVE)
#error "The VFT1 snapshot describes adaptive TP2 with padded tails"
#endif
namespace vfexpert { namespace token {
namespace d=::vfexpert::detail;
constexpr int magic=0x56465431;
constexpr int header=16;
constexpr int P=d::small_factor;
static_assert(sizeof(int)==4 && sizeof(d::Q8)==36 && d::threads==128);
static_assert(d::group_factor==8 && P==4 && d::group_min==4);
#ifdef VFEXPERT_HMMA
static_assert(d::hmma_min>16,"VFT1 supports the DP4A decode queue only");
#endif
constexpr int words(int n) {return header+8*n*(1+P);}
constexpr int bytes_per_matrix_expert(int t) {
    // 2048 superblocks of 256 weights per matrix, per expert, per TP rank.
    switch(t) {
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
static __global__ void copy_queue(int n,const int * ids,const int * q,int tg,int tu,int td,
                                  int bg,int bu,int bd,int * dst) {
    const int t=threadIdx.x,slots=8*n,jobs=q[0];
    if(!t) {
        dst[0]=magic;dst[1]=1;dst[2]=n;dst[3]=slots;
        dst[4]=P;dst[5]=jobs;dst[6]=tg;dst[7]=tu;dst[8]=td;
        dst[9]=slots/P;dst[10]=256*32/d::threads;
        dst[11]=2048*8/d::threads;dst[12]=d::threads;
        dst[13]=bg;dst[14]=bu;dst[15]=bd;
    }
    if(t<slots)dst[header+t]=ids[t];
    // Never expose stale scratch entries past the actual queue length.
    const int used=jobs>0 && jobs<=slots ? jobs*P : 0;
    for(int i=t;i<slots*P;i+=blockDim.x)
        dst[header+slots+i]=i<used ? q[1+i] : -1;
}
inline void snapshot(cudaStream_t stream,int n,const int * ids,int tg,int tu,int td,
                     const void * aux,int * dst) {
    if(!dst)return;
    const int bg=bytes_per_matrix_expert(tg),bu=bytes_per_matrix_expert(tu),bd=bytes_per_matrix_expert(td);
    if(n<d::group_min || n>16 || !ids || !aux || tg!=tu || !bg || !bu || !bd ||
       ((uintptr_t(ids)|uintptr_t(aux)|uintptr_t(dst))&3u))
        d::invalid("VFT1 requires the matching TP2 grouped DP4A path, 4 <= N <= 16");
    const auto * q=reinterpret_cast<const int *>(static_cast<const d::Q8 *>(aux)+n*64);
    copy_queue<<<1,128,0,stream>>>(n,ids,q,tg,tu,td,bg,bu,bd,dst);
}
} } // namespace vfexpert::token
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

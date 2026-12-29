#pragma once
// The pinned MTP block uses Q4_K for all three routed projections.
// Convert 32 raw blocks at a time to 256 aligned nibble vectors and a
// scale table. The short table uses 12 bits per pair, keeping size fixed.
#include "arithmetic.cuh"
#if defined(__CUDACC__)
#define VFE_D4 static __device__ __forceinline__
#else
#define VFE_D4 static inline
#endif
namespace vfexpert { namespace detail {
template<bool wide> struct Q4Direct {};
VFE_D4 U q4_pair(const block_q4_k & w,int g) {
    const uint8_t * s=w.scales;
    U sc=g<4 ? (s[g]&63) : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    U mn=g<4 ? (s[g+4]&63) : (s[g+4]>>4) | ((s[g]>>6)<<4);
    return sc|(mn<<6);
}
VFE_D4 Nibbles q4_unpack(const block_q4_k & w,int g){
    Nibbles v;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=0;j<4;++j) {
        const int index=8*(g/2)+2*j;
        const U lo=(load2(w.qs,index)>>(4*(g&1)))&0x0f0f0f0fu;
        const U hi=(load2(w.qs,index+1)>>(4*(g&1)))&0x0f0f0f0fu;
        v.v[j]=lo|(hi<<4);
    }
    return v;
}
template<bool wide> constexpr int q4_words=32*(wide ? 148 : 144)/4;
template<bool wide>
VFE_D4 void q4_store(const block_q4_k & w,U * tile,int i) {
    const int g=i&7;
    reinterpret_cast<Nibbles *>(tile)[i]=q4_unpack(w,g);
    const U pair=q4_pair(w,g);
    if constexpr (wide) {
        reinterpret_cast<uint16_t *>(tile+1024)[i]=uint16_t(pair);
    } else {
        auto * p=reinterpret_cast<uint8_t *>(tile+1024);
        p[i]=uint8_t(pair);
        if(!(g&1)) p[256+i/2]=uint8_t((pair>>8)|((q4_pair(w,g+1)>>4)&240));
    }
    if (!g) tile[q4_words<wide>-32+i/8]=U(w.d)|(U(w.dmin)<<16);
}
template<bool wide,bool cached=false>
VFE_D4 float q4_direct_dot(const void * src,int b,int g,const Q8 & x,int sum=0) {
    const U * tile=static_cast<const U *>(src)+(b>>5)*q4_words<wide>;
    const int i=(b&31)*8+g;
    const auto & v=reinterpret_cast<const Nibbles *>(tile)[i];
    U pair;
    if constexpr (wide) {
        pair=reinterpret_cast<const uint16_t *>(tile+1024)[i];
    } else {
        const auto * p=reinterpret_cast<const uint8_t *>(tile+1024);
        pair=p[i]|(((p[256+i/2]>>((g&1)*4))&15u)<<8);
    }
    const int sc=pair&63u,mn=pair>>6;
    const U d=tile[q4_words<wide>-32+(b&31)];
    int lo=0,hi=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int j=0;j<4;++j){
        lo=dot4(v.v[j]&0x0f0f0f0fu,x.qs,2*j,lo);
        hi=dot4((v.v[j]>>4)&0x0f0f0f0fu,x.qs,2*j+1,hi);
        if constexpr (!cached) sum=dot4(0x01010101u,x.qs,2*j+1,dot4(0x01010101u,x.qs,2*j,sum));
    }
    return fp16(uint16_t(d))*(x.d*(sc*(lo+hi))) - fp16(uint16_t(d>>16))*(x.d*(mn*sum));
}
#if defined(__CUDACC__)
template<bool wide> static __global__ void q4_tiles(const U * raw,U * dest) {
    __shared__ U original[q4_words<false>];
    const int t=threadIdx.x;
    for(int i=t;i<q4_words<false>;i+=256)
        original[i]=raw[blockIdx.x*q4_words<false>+i];
    __syncthreads();
    const auto & w=reinterpret_cast<const block_q4_k *>(original)[t/8];
    q4_store<wide>(w,dest+blockIdx.x*q4_words<wide>,t);
}
#endif
} } // namespace vfexpert::detail
#undef VFE_D4
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

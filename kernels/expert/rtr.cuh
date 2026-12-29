#pragma once
// Periodic Row Trellis: format constants, plain CPU decoder, SM70 register decoder.
// Format (codecs.py): a row of n weights is one little-endian bit string. Weight i adds k_i bits
// below weight i-1. Its state is the 12-bit window starting at bit total-end_i, zero above the row.
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__

// R is rate*100: 200, 225, 250, 275, 300.
template<int R> struct Rtr {
    static constexpr int L = R==200||R==300 ? 1 : R==250 ? 2 : 4;          // symbols in a period
    static constexpr int S = R*L/100;                                      // bits in a period
    static HD constexpr int k(int i) {                                     // shift width of symbol i
        if constexpr(R==200) return 2;
        else if constexpr(R==300) return 3;
        else if constexpr(R==250) return (i&1) ? 3 : 2;                    // 2,3
        else if constexpr(R==225) return (i&3)==3 ? 3 : 2;                 // 2,2,2,3
        else return (i&3)==0 ? 2 : 3;                                      // 2,3,3,3
    }
    static HD constexpr int end(int i) {                                   // bits used by symbols 0..i
        if constexpr(R==200) return 2*(i+1);
        else if constexpr(R==300) return 3*(i+1);
        else if constexpr(R==250) return (i>>1)*5 + ((i&1) ? 5 : 2);
        else if constexpr(R==225) return (i>>2)*9 + 2*(i&3) + ((i&3)==3 ? 3 : 2);
        else return (i>>2)*11 + 3*(i&3) + 2;
    }
    static HD constexpr int bits(int n) { return n/L*S; }
    static HD constexpr int words(int n) { return bits(n)/32; }            // exact for 768 and 4096
    static HD constexpr size_t record() { return 2*size_t(4096)*768*R/800 + 2*(4096+768); }
    static HD constexpr size_t w2_off() { return size_t(4096)*768*R/800 + 2*4096; }
};

// Plain CPU reference, one weight at a time, written from unpack_periodic_trellis_u32.
template<int R> static inline int cpu_state(const u32* row,int n,int i) {
    const int total=Rtr<R>::bits(n),pos=total-Rtr<R>::end(i);
    int s=0;
    for(int b=0;b<12;++b) if(pos+b<total) s|=int(row[(pos+b)>>5]>>((pos+b)&31)&1)<<b;
    return s;
}

// How a state becomes an FP16 value.
enum Tab { T_SMEM=0,      // 4096 x FP16, shared memory, one weight per load
           T_CONST=1,     // same table, constant memory
           T_GLOBAL=2,    // same table, global memory through L1
           T_REP8=3,      // eight copies in shared memory, each confined to 4 banks
           T_PAIR=4,      // 16384 x 2 FP16 in shared memory, two weights per load. Needs k=2 for the second weight
           T_Q8=5 };      // 32768 x 2 int8 in shared memory, two weights per load. NOT exact (0.8% rms)
// Pairs need a second weight with k=2. For rates 2.25 and 2.5 that holds at even positions, so a
// run of RL weights is visited as 0, RL-1, 1, 2, ... RL-2. The activations are stored in that order.
template<int R,int T> constexpr bool permuted = T==T_PAIR && (R==225 || R==250);
template<int T> constexpr int table_bytes = T==T_SMEM ? 8192 : T==T_CONST||T==T_GLOBAL ? 0 : 65536;
// Position k' in a permuted run -> weight.
HD constexpr int run_perm(int j,int RL) { return j==0 ? 0 : j==1 ? RL-1 : j-1; }

#ifdef __CUDACC__
__constant__ u32 c_table[2048];

struct Tables { const u16* g; const u32* pair; const u16* q8; };

template<int T> DEV void table_load(u32* sm,Tables t) {
    const int id=threadIdx.x,n=blockDim.x;
    if constexpr(T==T_SMEM) for(int i=id;i<512;i+=n) reinterpret_cast<uint4*>(sm)[i]=reinterpret_cast<const uint4*>(t.g)[i];
    if constexpr(T==T_REP8) for(int i=id;i<16384;i+=n) // word w of copy g lives at (w>>2)*32+4g+(w&3)
        sm[i]=reinterpret_cast<const u32*>(t.g)[(i>>5)*4+(i&3)];
    if constexpr(T==T_PAIR) for(int i=id;i<4096;i+=n) reinterpret_cast<uint4*>(sm)[i]=reinterpret_cast<const uint4*>(t.pair)[i];
    if constexpr(T==T_Q8) for(int i=id;i<4096;i+=n) reinterpret_cast<uint4*>(sm)[i]=reinterpret_cast<const uint4*>(t.q8)[i];
    __syncthreads();
}
DEV u32 pack16(u32 a,u32 b) { return __byte_perm(a,b,0x5410); }

// N bits starting at bit pos of w[], as an offset scaled by 2^SH.
template<int N,int SH> DEV u32 field(const u32* w,int pos) {
    const int i=pos>>5,s=pos&31; constexpr u32 m=((1u<<N)-1)<<SH;
    if(s+N<=32) return (s>=SH ? w[i]>>(s-SH) : w[i]<<(SH-s))&m;
    return __funnelshift_r(w[i],w[i+1],s-SH)&m;                            // here s>20, so s-SH>0
}
template<int T> DEV u32 look1(const u32* sm,Tables t,u32 off2) {           // off2 = state*2
    if constexpr(T==T_SMEM) return *reinterpret_cast<const u16*>(reinterpret_cast<const char*>(sm)+off2);
    else if constexpr(T==T_CONST) return *reinterpret_cast<const u16*>(reinterpret_cast<const char*>(c_table)+off2);
    else if constexpr(T==T_GLOBAL) return *reinterpret_cast<const u16*>(reinterpret_cast<const char*>(t.g)+off2);
    else if constexpr(T==T_REP8) {
        const u32 a=((off2&0x1ff0)<<3)|(off2&15)|((threadIdx.x&28)<<2);
        return *reinterpret_cast<const u16*>(reinterpret_cast<const char*>(sm)+a);
    } else return reinterpret_cast<const u16*>(reinterpret_cast<const char*>(sm)+off2*2)[1];   // pair table, second half
}
// Two int8 codes -> two FP16 integers in [-127,127], exact.
DEV u32 q8_half2(u32 c) {
    const u32 a=__byte_perm(c^0x8080u,0x64u,0x4140u);
    const __half2 off=__float2half2_rn(1152.0f),x=__hsub2(*reinterpret_cast<const __half2*>(&a),off);
    return *reinterpret_cast<const u32*>(&x);
}
// Pair j of a C-weight chunk. w[] holds the chunk's bits from bit 0 and at least 12 bits above it.
// First weight of a permuted run: pass low = state of weight RL-1, else -1.
template<int R,int T,int C> DEV u32 decode_pair(const u32* w,const u32* sm,Tables t,int j,bool first,u32 lastword) {
    constexpr int CB=Rtr<R>::bits(C);
    if constexpr(T==T_PAIR) {
        if constexpr(permuted<R,T>) if(j==0) {
            const u32 mid=*reinterpret_cast<const u32*>(reinterpret_cast<const char*>(sm)+(field<14,2>(w,CB-Rtr<R>::end(0))));
            if(!first) return mid;
            return pack16(look1<T>(sm,t,field<12,1>(w,CB-Rtr<R>::end(0))),look1<T>(sm,t,(lastword<<1)&0x1ffe));
        }
        const int i=permuted<R,T> ? 2*j : 2*j+1;
        return *reinterpret_cast<const u32*>(reinterpret_cast<const char*>(sm)+field<14,2>(w,CB-Rtr<R>::end(i)));
    } else if constexpr(T==T_Q8) {
        static_assert(R>=275,"15-bit pair index needs k=3 for the second weight");
        return q8_half2(*reinterpret_cast<const u16*>(reinterpret_cast<const char*>(sm)+field<15,1>(w,CB-Rtr<R>::end(2*j+1))));
    } else
        return pack16(look1<T>(sm,t,field<12,1>(w,CB-Rtr<R>::end(2*j))),look1<T>(sm,t,field<12,1>(w,CB-Rtr<R>::end(2*j+1))));
}

// A lane integrates one quarter (run) of a row: RL=K/4 weights in CH chunks of C.
template<int R,int K> struct Run {
    static constexpr int RL=K/4, C=K==768 ? 192 : (R==225||R==275) ? 256 : 128, CH=RL/C;
    static constexpr int CB=Rtr<R>::bits(C), CW=(CB+31)/32, RB=Rtr<R>::bits(RL);
    static constexpr int NW=CW+1;                                          // chunk words plus the word above
    static constexpr int ROWW=Rtr<R>::words(K);
    // Load chunk c (0 = first weights = highest bits) of quarter q of a row into w[0..CW].
    static DEV void load(const u32* row,int q,int c,u32* w,u32 above) {
        const int lo=RB*(4-q)-CB*(c+1);                                    // bit offset of the chunk
        if constexpr(K==4096) {                                            // always 8-byte aligned, CB%64==0
            const u32* p=row+(lo>>5);
            if constexpr(CW%4==0) {
#pragma unroll
                for(int i=0;i<CW/4;++i) { const uint4 v=reinterpret_cast<const uint4*>(p)[i]; w[4*i]=v.x;w[4*i+1]=v.y;w[4*i+2]=v.z;w[4*i+3]=v.w; }
            } else {
#pragma unroll
                for(int i=0;i<CW/2;++i) { const uint2 v=reinterpret_cast<const uint2*>(p)[i]; w[2*i]=v.x;w[2*i+1]=v.y; }
            }
            w[CW]= c ? above : q ? row[(lo+CB)>>5] : 0;
        } else if constexpr(R==200) {                                      // 48 bytes, 16-byte aligned
            const u32* p=row+(lo>>5);
#pragma unroll
            for(int i=0;i<CW/4;++i) { const uint4 v=reinterpret_cast<const uint4*>(p)[i]; w[4*i]=v.x;w[4*i+1]=v.y;w[4*i+2]=v.z;w[4*i+3]=v.w; }
            w[CW]= q ? p[CW] : 0;
        } else {                                                           // aligned 16-byte loads, then shift into place
            constexpr int MAXOFF= R==300 ? 64 : R==250 ? 96 : 112,NL=(MAXOFF+CB+12+127)/128;
            const size_t at=reinterpret_cast<size_t>(row)+(lo>>3); const int off=int(at&15)*8;
            const uint4* p=reinterpret_cast<const uint4*>(at&~size_t(15)); u32 r[4*NL+2];
#pragma unroll
            for(int i=0;i<NL;++i) { const uint4 v=p[i]; r[4*i]=v.x;r[4*i+1]=v.y;r[4*i+2]=v.z;r[4*i+3]=v.w; }
            r[4*NL]=r[4*NL+1]=0;
            const bool by2=off&64,by1=off&32;
#pragma unroll
            for(int i=0;i<4*NL;++i) r[i]=by2 ? r[i+2] : r[i];
            if constexpr(R!=300)
#pragma unroll
                for(int i=0;i<4*NL;++i) r[i]=by1 ? r[i+1] : r[i];
            if constexpr(CB%32!=0)
#pragma unroll
                for(int i=0;i<4*NL-1;++i) r[i]=__funnelshift_r(r[i],r[i+1],off&31);
#pragma unroll
            for(int i=0;i<=CW;++i) w[i]=r[i];
            if(q==0) {                                                     // nothing exists above the row
                if constexpr(CB%32!=0) w[CW-1]&=(1u<<(CB%32))-1;
                w[CW]=0;
            }
        }
    }
    static DEV u32 lastword(const u32* row,int q) { return row[(RB*(3-q))>>5]>>((RB*(3-q))&31); }
};
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

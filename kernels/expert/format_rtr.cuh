#pragma once
// Weight format plug-in for expert.cuh: Row Trellis rows re-tiled for warp loads.
// A format provides: tables and shared memory (setup), Rows<K> (load chunks of C weights, give pairs of FP16),
// the byte size of a code section and its scales. The multiply knows nothing else about the encoding.
//
// Tiled record: same sections, same size, same bits as the checkpoint record, codes permuted inside each group of 8 rows.
// Each row is cut into four quarter runs of K/4 weights. Word j of a run counts from the run's lowest bit.
// Words are stored in pieces of PW words, [tile][piece][quarter][row&7][PW words], so one warp load is contiguous.
// Runs that are no multiple of 16 bytes (K=768) end in 8-, 4- and 2-byte pieces.
#include "rtr.cuh"
#ifndef AHEAD
#define AHEAD 1        // 1: load the next chunk while the current one is multiplied
#endif
template<int R,int K> struct Tiled {
    static constexpr int RL=K/4, RB=Rtr<R>::bits(RL), ROWB=Rtr<R>::bits(K)/8;
    static_assert(Rtr<R>::bits(K)%32==0 && RB%16==0,"row or quarter not aligned");
    static constexpr int C= RL<256 ? RL : (R==225||R==275) ? 256 : 128, CH=RL/C, CB=Rtr<R>::bits(C), CW=(CB+31)/32;
    static constexpr int PW= CH==1 ? 4 : CW%4==0 ? 4 : 2;
    static_assert(RL%C==0 && (CH==1 || CW%PW==0));
    // Host: visit every piece as (row-major offset, tiled offset, bytes). rows%8==0.
    template<class V> static void pieces(int rows,V visit) {
        for(int r=0;r<rows;++r) for(int q=0;q<4;++q) {
            const size_t run=size_t(r)*ROWB+(3-q)*(RB/8),tile=size_t(r&~7)*ROWB; const int lane=q*8+(r&7);
            int at=0; // bytes of the run done
            for(int size: {PW*4,8,4,2}) while(RB/8-at>=size) { visit(run+at,tile+size_t(at)*32+lane*size,size); at+=size; }
        }
    }
    static void pack(const u8* src,u8* dst,int rows) { pieces(rows,[&](size_t s,size_t d,int n) { memcpy(dst+d,src+s,n); }); }
    static void unpack(const u8* src,u8* dst,int rows) { pieces(rows,[&](size_t s,size_t d,int n) { memcpy(dst+s,src+d,n); }); }
};
// Re-tile a whole expert record: [A codes][A scales][B codes][B scales], A is M x K, B is K x M.
template<int R,int K,int M> static void pack_record(const u8* src,u8* dst) {
    const size_t a=size_t(M)*Tiled<R,K>::ROWB,b=size_t(K)*Tiled<R,M>::ROWB;
    Tiled<R,K>::pack(src,dst,M); memcpy(dst+a,src+a,2*M);
    Tiled<R,M>::pack(src+a+2*M,dst+a+2*M,K); memcpy(dst+a+2*M+b,src+a+2*M+b,2*K);
}
// The inverse: tiled record -> checkpoint record.
template<int R,int K,int M> static void unpack_record(const u8* src,u8* dst) {
    const size_t a=size_t(M)*Tiled<R,K>::ROWB,b=size_t(K)*Tiled<R,M>::ROWB;
    Tiled<R,K>::unpack(src,dst,M); memcpy(dst+a,src+a,2*M);
    Tiled<R,M>::unpack(src+a+2*M,dst+a+2*M,K); memcpy(dst+a+2*M+b,src+a+2*M+b,2*K);
}

#ifdef __CUDACC__
template<int R,int TAB> struct RtrFormat {
    typedef Tables Args; static constexpr int smem=table_bytes<TAB>;
    static DEV void setup(u32* sm,Args t) { table_load<TAB>(sm,t); }
    static HD constexpr size_t code_bytes(int rows,int k) { return size_t(rows)*Rtr<R>::bits(k)/8; }
    template<int K> static constexpr bool perm=permuted<R,TAB>;            // visiting order run_perm(j,K/4) in each quarter
    // The 32 lanes hold 8 rows x 4 quarters. Chunk ch covers weights ch*C .. of every quarter.
    template<int K> struct Rows {
        typedef Tiled<R,K> Q; static constexpr int C=Q::C, CH=Q::CH;
        u32 w[Q::CW+1],n[Q::CW],above,last; const u8* tile; int lane;
        DEV void fetch(int ch) {                                           // start loading chunk ch into n[]
            if constexpr(CH>1) {
                const int j0=Q::CW*(CH-1-ch);
#pragma unroll
                for(int i=0;i<Q::CW;i+=Q::PW) {
                    const u8* p=tile+size_t(j0+i)*128+lane*(Q::PW*4);
                    if constexpr(Q::PW==4) { const uint4 v=*reinterpret_cast<const uint4*>(p); n[i]=v.x;n[i+1]=v.y;n[i+2]=v.z;n[i+3]=v.w; }
                    else { const uint2 v=*reinterpret_cast<const uint2*>(p); n[i]=v.x;n[i+1]=v.y; }
                }
            } else {
                constexpr int B=Q::RB/8,a=B/16*4,b=(B&8) ? 2 : 0,c=(B&4) ? 1 : 0;
#pragma unroll
                for(int i=0;i<a;i+=4) { const uint4 v=*reinterpret_cast<const uint4*>(tile+i*128+lane*16); n[i]=v.x;n[i+1]=v.y;n[i+2]=v.z;n[i+3]=v.w; }
                if constexpr(b>0) { const uint2 v=*reinterpret_cast<const uint2*>(tile+a*128+lane*8); n[a]=v.x;n[a+1]=v.y; }
                if constexpr(c>0) n[a+b]=*reinterpret_cast<const u32*>(tile+(a+b)*128+lane*4);
                if constexpr((B&2)>0) n[a+b+c]=*reinterpret_cast<const u16*>(tile+(a+b+c)*128+lane*2);
            }
        }
        DEV void begin(const u8* codes,int rowtile,int l) {               // l = quarter*8 + row of this lane
            lane=l; tile=codes+size_t(rowtile)*8*Q::ROWB; fetch(0);
            if constexpr(CH>1) last=*reinterpret_cast<const u32*>(tile+lane*(Q::PW*4));
        }
        DEV void advance(int ch) {                                         // chunk ch becomes current, ch+1 starts loading
            if(!AHEAD && CH>1 && ch>0) fetch(ch);
            if(ch==0) {
                if constexpr(CH==1) last=n[0];
                const u32 left=__shfl_sync(~0u,last,(threadIdx.x-4)&31); above=lane<8 ? 0 : left;   // low word of the quarter before
            } else above=w[0];
#pragma unroll
            for(int i=0;i<Q::CW;++i) w[i]=n[i];
            if constexpr(Q::CB%32!=0) { w[Q::CW-1]|=above<<16; w[Q::CW]=above>>16; } else w[Q::CW]=above;
            if constexpr(AHEAD && CH>1) if(ch+1<CH) fetch(ch+1);
        }
        DEV u32 pair(const u32* sm,Args t,int j,bool first) const { return decode_pair<R,TAB,C>(w,sm,t,j,first,last); }
    };
};
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

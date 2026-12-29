#pragma once
// VoltaFlow native Qwen4exp text QSA. No GGUF or inference library dependency.
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__CUDA__)
# define VFQSA_HD __host__ __device__
#else
# define VFQSA_HD
#endif

namespace vfqsa {
struct Norms {
    const float *q,*k,*iq,*ik;  // 256,256,128,128
};
struct Proj {
    const float *qg,*k,*v,*iq,*ik; // [B*T, 4096*H,256*H,256*H,512,128] as separate arrays
    const int *rope_delta=nullptr;  // optional per-slot 1D delta (for multimodal decode)
    const int *mrope=nullptr;       // optional [L*3] packed (t,h,w) positions for B=1 multimodal prefill
};

namespace detail {
constexpr int top=512, width=256, iwidth=128, ring=64, bins=2048, cohort=256;
constexpr int pitch=2080, chunk=128, max_capacity=1048576;
struct TierCaps {
    int count=0;
    int cap[16]{};
};
inline const TierCaps& tier_caps() {
    static const TierCaps tc=[](){
        TierCaps r{};
        const char* s=std::getenv("VF_SLOT_CAPS");
        if (!s || !*s) return r;
        const char* p=s;
        while (*p) {
            while (*p==' ' || *p=='\t' || *p==',') ++p;
            if (!*p) break;
            char* end=nullptr;
            long v=std::strtol(p,&end,10);
            if (end==p || v<=0) { r.count=-1; return r; }
            if (*end=='k' || *end=='K') { v*=1024; ++end; }
            if (v<64 || v>max_capacity || r.count>=16) { r.count=-1; return r; }
            r.cap[r.count++]=int(v);
            p=end;
        }
        return r;
    }();
    return tc;
}
inline int slot_capacity(int slot,int fallback_C) {
    const auto& tc=tier_caps();
    if (tc.count>0 && slot>=0 && slot<tc.count) return tc.cap[slot];
    return fallback_C;
}
struct alignas(16) Decision {
    unsigned tag, need, count, filled;
    unsigned boundary[cohort];
};
struct Plan {
    int B,T,C,H,G,R,S,words;
    std::size_t k,v,pk,rk,cache;
    std::size_t q,iq,score,hist,cut,mask,ids,logits,prob,partial,scratch;
    int pk_base[16]{};
    int tiered=0;
    VFQSA_HD inline std::size_t pk_slot(int b) const {
        return tiered ? std::size_t(pk_base[b]) : std::size_t(b)*G;
    }
};

inline bool valid(int B,int T,int C,int H) {
    return B>=1 && B<=16 && T>=1 && T<=C && C<=max_capacity && (H==1 || H==2);
}
inline Plan plan(int B,int T,int C,int H) {
    Plan p{};
    if (!valid(B,T,C,H)) return p;
    p.B=B; p.T=T; p.C=C; p.H=H; p.G=(C+3)/4;
    p.R=(B*T<chunk ? B*T : chunk);
    p.words=(p.G+31)/32;
    p.S=64;
    while (p.S*p.R*H>512) p.S/=2;
    std::size_t pos=0;
    auto alloc=[&](std::size_t bytes) {
        auto start=pos;
        pos=(pos+bytes+255u)&~std::size_t(255u);
        return start;
    };
    // FP16 keys [B,H,G,32,4,8], values [B,H,G,256,4].
    p.k=alloc(std::size_t(B)*H*p.G*4*width*2);
    p.v=alloc(std::size_t(B)*H*p.G*4*width*2);
    p.pk=alloc(std::size_t(B)*p.G*iwidth*2);    // pooled, normalized and rotated
    p.rk=alloc(std::size_t(B)*ring*iwidth*2);   // raw, for partial groups and MTP rewind
    p.cache=pos;
    pos=0;
    const std::size_t rows=p.R, heads=rows*H;
    // Reserve FP32 width for differential builds, even in the default HMMA path.
    p.q=alloc(heads*8*width*4);
    p.iq=alloc(rows*4*iwidth*4);
    p.score=alloc(rows*p.G*4);
    p.hist=alloc(rows*bins*4);
    p.cut=alloc(rows*sizeof(Decision));
    p.mask=alloc(rows*p.words*4);
    p.ids=alloc(rows*top*4);
    p.logits=alloc(heads*8*pitch*4);
    p.prob=alloc(heads*8*pitch*4);
    // Maximum across all smaller launches permits allocating once for max T or B.
    p.partial=alloc((heads*64<512 ? heads*64 : 512)*8*width*4);
    p.scratch=pos;
    return p;
}
// A logical batch may write contiguous slots of a larger per-layer allocation.
// The scratch and tensor strides stay local to the logical batch.
inline Plan slot_plan(int B,int T,int C,int H,int first_slot,int num_slots) {
    if (num_slots==0) num_slots=B;
    if (!valid(B,T,C,H) || !valid(num_slots,1,C,H) ||
        first_slot<0 || B>num_slots || first_slot>num_slots-B) return Plan{};
    auto p=plan(B,T,C,H);
    auto storage=plan(num_slots,1,C,H);
    const auto gi=std::size_t(first_slot)*p.G;
    p.k=storage.k+gi*H*2048;
    p.v=storage.v+gi*H*2048;
    p.pk=storage.pk+gi*256;
    p.rk=storage.rk+std::size_t(first_slot)*ring*256;
    p.cache=storage.cache;
    return p;
}
VFQSA_HD constexpr int full(int len) { return len>>2; }
VFQSA_HD constexpr int selected(int len) { return full(len)<top ? full(len) : top; }
VFQSA_HD constexpr int visible(int len) { return 4*selected(len)+(len&3); }
VFQSA_HD constexpr int bucket_bits(unsigned bits) {
    const int i=int(bits>>17)-(127-16)*64;
    return i<0 ? 0 : (i<bins ? i : bins-1);
}
VFQSA_HD constexpr std::size_t group_at(const Plan& p,int b,int h,int g) {
    return (std::size_t(b)*p.H+h)*p.G+g;
}
VFQSA_HD constexpr std::size_t key_at(std::size_t group,int slot,int j) {
    return group*1024+((j>>3)*4+slot)*8+(j&7);
}
VFQSA_HD constexpr std::size_t val_at(std::size_t group,int slot,int j) {
    return group*1024+j*4+slot;
}
VFQSA_HD constexpr int row_lane(int lane) {
    return ((lane&15)>>2)*8+(lane>>4)*4+(lane&3);
}
VFQSA_HD constexpr int mma_row(int lane,int j) {
    return (lane&1)+(lane>>4)*4+(j&2);
}
VFQSA_HD constexpr int mma_col(int lane,int j) {
    return ((lane&15)>>2)*8+(lane&2)+(j&5);
}
} // namespace detail

inline std::size_t cache_bytes(int B,int C,int H=2) {
    return detail::plan(B,1,C,H).cache;
}
inline std::size_t scratch_bytes(int B,int T,int C,int H=2) {
    return detail::plan(B,T,C,H).scratch;
}
} // namespace vfqsa
#undef VFQSA_HD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

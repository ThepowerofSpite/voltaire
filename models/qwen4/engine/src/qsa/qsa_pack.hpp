#pragma once
#include "qsa_layout.hpp"
#ifdef VF_COLD_ALIAS
#include "cold_alias.hpp"
#endif
#include <cstdlib>
#if defined(__CUDACC__) || defined(__CUDA__)
# define VFPACK_HD __host__ __device__
#else
# define VFPACK_HD
#endif
namespace vfcache {
using vfqsa::Proj;
using vfqsa::Norms;
struct Config {
    int bits=16;
    int first=1024;
    int tail=1024;
};
inline int read_setting(const char* name,int fallback) {
    const char* p=std::getenv(name);
    if (!p) return fallback;
    char* stop=nullptr;
    long x=std::strtol(p,&stop,10);
    return p==stop || *stop || x<0 || x>1048576 ? -1 : int(x);
}
inline const Config& settings() {
#ifdef VFQSA_F32
    static const Config cfg{};
#else
    static const Config cfg={read_setting("VF_QSA_BITS",16),read_setting("VF_QSA_FIRST",1024),
                             read_setting("VF_QSA_TAIL",1024)};
#endif
    return cfg;
}
namespace wire {
constexpr int slack=vfqsa::detail::chunk/4+1;
struct Layout {
    vfqsa::detail::Plan p;
    int front,tail,hot,cold,kbits;
    std::size_t ck,cv,ks,vs;
#ifdef VF_COLD_ALIAS
    vfcold::Map alias{};
    int alias_vbits=0;
#endif
    int cold_base[16]{},cold_len[16]{};
    int tiered=0;
    VFPACK_HD inline std::size_t hot_id(int b,int h,int g) const {
        int i=g<front ? g : front+(g-front)%(hot-front);
        return (std::size_t(b)*p.H+h)*hot+i;
    }
    VFPACK_HD inline std::size_t cold_id(int b,int h,int g) const {
#ifdef VF_COLD_ALIAS
        if(alias.shared)return alias.id(b,h,g);
#endif
        if(tiered)return std::size_t(cold_base[b])*p.H+std::size_t(h)*cold_len[b]+(g-front);
        return (std::size_t(b)*p.H+h)*cold+(g-front);
    }
};
inline Layout layout(Config cfg,int B,int T,int C,int H,int first_slot=0,int num_slots=0) {
    using namespace vfqsa::detail;
    if (num_slots==0) num_slots=B;
    Layout z{};
    z.p=slot_plan(B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || cfg.bits==16) return z;
    if ((cfg.bits!=66 && cfg.bits!=86 && cfg.bits!=6) ||
        cfg.first<0 || cfg.first>max_capacity || cfg.tail<4 || cfg.tail>max_capacity ||
        (cfg.first&3) || (cfg.tail&3)) return Layout{};
    z.front=cfg.first/4;
    z.tail=cfg.tail/4;
    if (C/4<=z.front+z.tail) return z;
    z.kbits=cfg.bits==86 ? 8 : 6;
    z.cold=C/4-z.front-z.tail;
    int hot=z.front+z.tail+slack;
    z.hot=z.p.G<hot ? z.p.G : hot;
    // A physical slot has separate aligned base ranges. Cold and recent
    // storage do not overlap while a whole chunk is being processed.
    std::size_t pos=0;
    auto alloc=[&](std::size_t bytes_per_slot) {
        std::size_t offset=pos+std::size_t(first_slot)*bytes_per_slot;
        pos=(pos+std::size_t(num_slots)*bytes_per_slot+255)&~std::size_t(255);
        return offset;
    };
    z.p.k=alloc(std::size_t(H)*z.hot*2048);
    z.p.v=alloc(std::size_t(H)*z.hot*2048);
    const auto& tc=tier_caps();
    if (tc.count>0) {
        if (tc.count!=num_slots) return Layout{};
        std::size_t pk_off=0,pk_tot=0,cold_off=0,cold_tot=0;
        for (int s=0;s<num_slots;++s) {
            if (tc.cap[s]>C) return Layout{};
            int gs=(tc.cap[s]+3)/4;
            int cs=tc.cap[s]/4>z.front+z.tail ? tc.cap[s]/4-z.front-z.tail : 0;
            if (s==first_slot) { pk_off=pk_tot; cold_off=cold_tot; }
            if (s>=first_slot && s<first_slot+B) {
                z.p.pk_base[s-first_slot]=int(pk_tot-pk_off);
                z.cold_base[s-first_slot]=int(cold_tot-cold_off);
                z.cold_len[s-first_slot]=cs;
            }
            pk_tot+=std::size_t(gs);
            cold_tot+=std::size_t(cs);
        }
        z.p.tiered=1; z.tiered=1;
        z.p.pk=pos+pk_off*256;
        pos=(pos+pk_tot*256+255)&~std::size_t(255);
        z.p.rk=alloc(ring*256);
        z.cold=int(cold_tot);
        auto alloc_cold=[&](std::size_t elem_bytes) {
            std::size_t offset=pos+cold_off*std::size_t(H)*elem_bytes;
            pos=(pos+cold_tot*std::size_t(H)*elem_bytes+255)&~std::size_t(255);
            return offset;
        };
        z.ck=alloc_cold(std::size_t(z.kbits)*128);
        z.cv=alloc_cold(768);
        z.ks=alloc_cold(64);
        z.vs=alloc_cold(64);
        z.p.cache=pos;
        return z;
    }
    z.p.pk=alloc(std::size_t(z.p.G)*256);
    z.p.rk=alloc(ring*256);
#ifdef VF_COLD_ALIAS
    if(vfcold::arrange(z,first_slot,num_slots,z.kbits,6,pos))return z;
#endif
    z.ck=alloc(std::size_t(H)*z.cold*z.kbits*128);
    z.cv=alloc(std::size_t(H)*z.cold*768);
    z.ks=alloc(std::size_t(H)*z.cold*64);
    z.vs=alloc(std::size_t(H)*z.cold*64);
    z.p.cache=pos;
    return z;
}
VFPACK_HD inline float sign(int j,int side) {
    unsigned x=(j+1)*0x7feb352du+unsigned(side)*0x85ebca6bu;
    x^=x>>16;x*=0x846ca68bu;x^=x>>16;
    return x&1 ? -1.f : 1.f;
}
VFPACK_HD inline unsigned four(unsigned a,unsigned b,unsigned c,unsigned d) {
    return a|(b<<6)|(c<<12)|(d<<18);
}
struct Key6 {unsigned lo[4],hi[2];};
VFPACK_HD inline Key6 pack(const unsigned char* q) {
    Key6 z{};
    #ifdef __CUDACC__
    #pragma unroll
    #endif
    for (int w=0;w<4;w++) {
        const unsigned char* x=q+8*w;
        unsigned a=four(x[0],x[2],x[4],x[6]);
        unsigned b=four(x[1],x[3],x[5],x[7]);
        z.lo[w]=(a&65535u)|(b<<16);
        z.hi[w>>1]|=((a>>16)|(b&0xff0000u))<<(8*(w&1));
    }
    return z;
}
VFPACK_HD inline unsigned upper(unsigned lo,unsigned hi,int w) {
#ifdef __CUDA_ARCH__
    return (w&1) ? __byte_perm(lo,hi,0x7351) : __byte_perm(lo,hi,0x6341);
#else
    unsigned x=hi>>(8*(w&1));
    return ((lo>>8)&0x00ff00ffu)|((x&0x00ff00ffu)<<8);
#endif
}
struct Segments {
    int left,hot,cold,hot_parts,parts;
    VFPACK_HD inline int index(bool cold_side,int j) const {
        return cold_side ? left+j : (j<left ? j : j+cold);
    }
};
VFPACK_HD inline Segments segments(int left,int cold,int count,int max_parts) {
    int hot=count-cold,parts=count<max_parts ? count : max_parts;
    int hp=parts;
    if (hot && cold) {
        hp=(hot*parts+count/2)/count;
        if (hp<1) hp=1;
        if (hp>=parts) hp=parts-1;
    } else if (!hot) hp=0;
    return {left,hot,cold,hp,parts};
}
} // namespace wire

inline std::size_t cache_bytes(int B,int C,int H=2) {
    return wire::layout(settings(),B,1,C,H).p.cache;
}
inline std::size_t scratch_bytes(int B,int T,int C,int H=2) {
    return vfqsa::scratch_bytes(B,T,C,H);
}
} // namespace vfcache
#undef VFPACK_HD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

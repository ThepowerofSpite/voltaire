#pragma once
// Host-side native QSA storage policy. Use the same H, slots and capacity for
// every offset. Policies are process-static to keep cached graph addresses stable.
#include "qsa_pack.hpp"
namespace vflayer {
using vfcache::Config;
using vfcache::Proj;
using vfcache::Norms;
using vfcache::wire::Layout;
struct Policy {
    Config base;
    int depth,split,draft,fast;
};
inline const Policy& settings() {
    static const Policy p{
        vfcache::settings(),
        vfcache::read_setting("VF_QSA_DEPTH",0),vfcache::read_setting("VF_QSA_SPLIT",5),
        vfcache::read_setting("VF_QSA_DRAFT",0),vfcache::read_setting("VF_QSA_FAST",0)
    };
    return p;
}
inline Config select(const Policy& policy,int layer) {
    auto c=policy.base;
    if (layer<0 || layer>40 || (layer<40 && layer%4!=3) || policy.split<0 || policy.split>10 ||
        (policy.depth!=0 && policy.depth!=46 && policy.depth!=68) || policy.fast<0 || policy.fast>1)
        return Config{-1,0,0};
    if (layer==40) {
        if (policy.draft) c.bits=policy.draft;
        else if (policy.depth) c.bits=policy.depth==46 ? 66 : 86;
    } else if (policy.depth) {
        bool low=(layer/4)<policy.split;
        c.bits=policy.depth==46 ? (low ? 44 : 66) : (low ? 66 : 88);
    }
    return c;
}
inline Layout layout(Config c,int B,int T,int C,int H,int slot=0,int slots=0) {
    if (c.bits!=44 && c.bits!=88) return vfcache::wire::layout(c,B,T,C,H,slot,slots);
    const int bits=c.bits/11;
    c.bits=66;
    if (!slots) slots=B;
    auto z=vfcache::wire::layout(c,B,T,C,H,slot,slots);
    if (!z.p.cache || !z.cold) return z;
    // The direct ring, learned index keys and caller scratch are invariant.
    // Recompute only the four physical ranges after the index-key ring.
    z.kbits=bits;
#ifdef VF_COLD_ALIAS
    if(z.alias.shared) {
        auto start=z.ck-z.alias.skip()*768;
        if(!vfcold::arrange(z,slot,slots,bits,bits,start))return {};
        return z;
    }
#endif
    if (z.tiered) {
        const auto& tc=vfqsa::detail::tier_caps();
        std::size_t cold_off=0,cold_tot=std::size_t(z.cold);
        for (int s=0;s<slot;++s) {
            int cs=tc.cap[s]/4>z.front+z.tail ? tc.cap[s]/4-z.front-z.tail : 0;
            cold_off+=std::size_t(cs);
        }
        std::size_t pos=z.ck-cold_off*std::size_t(H)*768;
        auto alloc_cold=[&](std::size_t elem_bytes) {
            auto offset=pos+cold_off*std::size_t(H)*elem_bytes;
            pos=(pos+cold_tot*std::size_t(H)*elem_bytes+255)&~std::size_t(255);
            return offset;
        };
        z.ck=alloc_cold(std::size_t(bits)*128);
        z.cv=alloc_cold(std::size_t(bits)*128);
        z.ks=alloc_cold(64);
        z.vs=alloc_cold(64);
        z.p.cache=pos;
        return z;
    }
    std::size_t pos=z.ck-std::size_t(slot)*H*z.cold*768;
    auto allocate=[&](std::size_t per_slot) {
        auto offset=pos+std::size_t(slot)*per_slot;
        pos=(pos+std::size_t(slots)*per_slot+255)&~std::size_t(255);
        return offset;
    };
    z.ck=allocate(std::size_t(H)*z.cold*bits*128);
    z.cv=allocate(std::size_t(H)*z.cold*bits*128);
    z.ks=allocate(std::size_t(H)*z.cold*64);
    z.vs=allocate(std::size_t(H)*z.cold*64);
    z.p.cache=pos;
    return z;
}
inline int block_at(int attention_ordinal) {
    return attention_ordinal==10 ? 40 : 4*attention_ordinal+3;
}
inline std::size_t total_bytes(const Policy& policy,int count,int slots,int C,int H) {
    if (count<0 || count>11) return 0;
    std::size_t sum=0;
    for (int i=0;i<count;i++) {
        auto z=layout(select(policy,block_at(i)),slots,1,C,H);
        if (!z.p.cache) return 0;
        sum+=z.p.cache;
    }
    return sum;
}
inline std::size_t total_bytes(int count,int slots,int C,int H=2) {
    return total_bytes(settings(),count,slots,C,H);
}
inline std::size_t cache_bytes(int layer,int slots,int C,int H=2) {
    return layout(select(settings(),layer),slots,1,C,H).p.cache;
}
inline std::size_t scratch_bytes(int B,int T,int C,int H=2) {
    return vfqsa::scratch_bytes(B,T,C,H);
}
} // namespace vflayer
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

#pragma once
#include <cstddef>
#if defined(__CUDACC__) || defined(__CUDA__)
# define VFCOLD_HD __host__ __device__
#else
# define VFCOLD_HD
#endif
namespace vfcold {
// Translation from logical, slot-local cold groups to an allocation beginning
// with a shared [head,group] run and ending in [slot,head,group] private runs.
struct Map {
    int first_slot,heads,front,shared,private_groups;
    VFCOLD_HD constexpr std::size_t id(int b,int h,int g) const {
        int i=g-front;
        if(i<shared)return std::size_t(h)*shared+i;
        return std::size_t(heads)*shared+
               (std::size_t(first_slot+b)*heads+h)*private_groups+i-shared;
    }
    constexpr std::size_t skip() const {
        return std::size_t(heads)*(shared+first_slot*private_groups);
    }
};
#ifdef VF_COLD_ALIAS
// Register once at single-threaded startup, before constructing any engine.
// No borrowed pointers. The value must remain fixed over the graph lifetime.
// The caller must check exact common ancestry on every batch before prefill.
namespace detail {inline int& registration(){static int n=-1;return n;}}
inline bool configure(int positions) {
    auto& current=detail::registration();
    if(positions<0 || positions>1048572 || positions%4 || (current!=-1 && current!=positions))return false;
    current=positions;
    return true;
}
inline int positions(){int n=detail::registration();return n>=0?n:0;}
template<class Layout>
inline bool arrange(Layout& z,int slot,int slots,int kb,int vb,std::size_t start) {
    int n=positions(),shared=n/4-z.front-z.tail;
    // Inactive rows in fixed-size decoding may receive a dummy call starting
    // at zero. They must never evict a shared group at width up to eight.
    if(!n || slots<2 || n>z.p.C-4 || z.front+z.tail<2 || shared<=0 || shared>=z.cold)return false;
    int suffix=z.cold-shared;
    z.alias={slot,z.p.H,z.front,shared,suffix};
    z.alias_vbits=vb;
    std::size_t groups=std::size_t(z.p.H)*(shared+slots*suffix);
    auto field=[&](int bytes) {
        // Public offsets and differences between neighboring slots identify
        // the private payload only. SlotMover and compaction can retain their
        // original loop. Device addressing subtracts skip() to see the base.
        auto offset=start+z.alias.skip()*bytes;
        start=(start+groups*bytes+255u)&~std::size_t(255);
        return offset;
    };
    z.ck=field(kb*128);z.cv=field(vb*128);z.ks=field(64);z.vs=field(64);
    z.p.cache=start;
    return true;
}
#endif
} // namespace vfcold
#undef VFCOLD_HD
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

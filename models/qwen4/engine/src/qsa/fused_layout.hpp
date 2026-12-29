#pragma once
#include "qsa_layers.hpp"
namespace vffused {
using vfcache::Config;
using vfcache::Norms;
using vfcache::Proj;
using vfcache::wire::Layout;
inline int max_parts(int tile) {
    // At most 512 selected groups and one partial. Splitting the two ordered
    // runs separately needs ceil(a/k)+ceil(b/k) <= 1+ceil((a+b-1)/k).
    return (tile==64 || tile==128 || tile==256) ? 1+2048/tile : 0;
}
inline Layout layout(Config cfg,int B,int T,int C,int H,int slot,int slots,int tile) {
    auto z=vflayer::layout(cfg,B,T,C,H,slot,slots);
    const int n=max_parts(tile);
    if (!z.p.cache || !n) return {};
    auto& p=z.p;
    const auto count=std::size_t(p.R)*H*n;
    p.S=n;
    p.partial=p.logits+((count*64+255)&~std::size_t(255));
    if (p.partial+count*8192>p.scratch) return {};
    return z;
}
} // namespace vffused
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

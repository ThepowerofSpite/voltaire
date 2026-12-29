#pragma once
// A capacity of at most 2051 means floor(C/4)<=512. The learned index
// cannot affect any output. This layout stores only raw FP16 K and V.
#include "qsa_layout.hpp"
namespace vfstatic {
using vfqsa::Norms;
using vfqsa::Proj;
constexpr int max_dense=4*vfqsa::detail::top+3;
inline std::size_t cache_bytes(int slots,int C,int H=2) {
    return C<=max_dense ? vfqsa::detail::plan(slots,1,C,H).pk : 0;
}
inline std::size_t scratch_bytes(int B,int T,int C,int H=2) {
    return C<=max_dense ? vfqsa::scratch_bytes(B,T,C,H) : 0;
}
struct Layout {
    vfqsa::detail::Plan p;
    int bound,parts;
};
inline Layout layout(int B,int T,int C,int H,int slot,int slots,int bound,int tile) {
    using namespace vfqsa::detail;
    auto p=slot_plan(B,T,C,H,slot,slots);
    if (!p.cache || C>max_dense) return {};
    if (!bound) bound=C;
    if (bound<T || bound>C) return {};
    p.cache=cache_bytes(slots ? slots : B,C,H);
    p.pk=p.rk=0;
    if (tile==-1) return {p,C,0};
    if (tile!=32 && tile!=64 && tile!=128 && tile!=256) return {};
    int parts=(bound+tile-1)/tile;
    if (parts>64) return {};
    // In a fused tile no global score or probability matrix is materialized.
    // Reuse the combined logits, prob and partial allocation for (max,sum)
    // records followed by the 8 x 256 partial output of every split.
    auto work=std::size_t(p.R)*H*parts;
    auto peak=(work*64+255)&~std::size_t(255);
    p.partial=p.logits+peak;
    if (p.partial+work*8192>p.scratch) return {};
    p.S=parts;
    return {p,bound,parts};
}
} // namespace vfstatic
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

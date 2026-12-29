#pragma once
// Logical address ranges can share a physical page (including across slots).
// Rebuild the union on resize, so shrinking one lane never frees a neighbour's data.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace vfkv {
constexpr int lanes = 16;
constexpr int quantum = 8192;
constexpr int guard = 64;
inline int grant(int tokens, int window) {
    if (tokens < 0 || tokens > window || window > 1048576)
        throw std::out_of_range("KV request exceeds the model window");
    return tokens ? std::min(window, ((tokens + guard + quantum - 1) / quantum) * quantum) : 0;
}
struct Span {
    int slot;
    size_t start, bytes, unit;
    int tokens_per_unit;
    size_t used(int tokens) const {
        return !unit ? bytes : std::min(bytes, ((size_t(tokens)+tokens_per_unit-1)/tokens_per_unit)*unit);
    }
};
struct Plan {
    size_t size, page;
    std::vector<Span> spans;
    void add(int slot, size_t offset, size_t bytes, size_t unit=0, int group=1) {
        if (slot < 0 || slot >= lanes || !bytes || group < 1 || offset > size || bytes > size-offset)
            throw std::out_of_range("Invalid KV span");
        spans.push_back({slot,offset,bytes,unit,group});
    }
    std::vector<unsigned char> pages(const int* demand) const {
        std::vector<unsigned char> mask((size+page-1)/page);
        for (auto s : spans) {
            auto len=s.used(demand[s.slot]);
            if (len) std::fill(mask.begin()+s.start/page,mask.begin()+(s.start+len+page-1)/page,1);
        }
        return mask;
    }
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

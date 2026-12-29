#pragma once
#include <algorithm>
#include <cstddef>

namespace m5 {
// The original minimum hot set keeps each layer within the streaming ring.
// Share only the remaining allowance. Even three short turns should fit
// without repeatedly evicting and reloading weights.
constexpr size_t shared_bytes = size_t(2944) << 20;
constexpr size_t slab_bytes = size_t(128) << 20;
constexpr size_t short_turns = size_t(256) << 20;
constexpr size_t expert_slabs(size_t kv) {
    const auto reserve = std::max(kv, short_turns);
    return reserve >= shared_bytes ? 0 : (shared_bytes - reserve) / slab_bytes;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

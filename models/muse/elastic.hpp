#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

// One scheduler thread owns the pool. A block has the same token range on
// both GPUs. No lane is visible to a kernel until all of its arrays exist.
namespace muse_kv {
constexpr std::size_t MiB = 1u << 20;
constexpr int guard = 64;
using Bytes = std::array<std::size_t, 2>;

struct Budget {
    // Measured once after loading the model, private rings and scratch.
    Bytes available{};  // after subtracting safety and vision headroom
    Bytes voice{};
    std::size_t ceiling = 0;  // optional per-device KV cap in bytes
    // Beyond the VRAM budget a single long turn may use bounded, mapped host pages.
    int solo_blocks = 0;
    int block_tokens = 0;
    std::size_t block_bytes = 0;

    int blocks(int logical) const {
        return logical ? (logical + guard + block_tokens - 1) / block_tokens : 0;
    }
    int capacity(Bytes request) const {
        std::size_t bytes = ceiling ? ceiling : SIZE_MAX;
        for (int d = 0; d < 2; ++d) {
            if (request[d] > available[d]) return -1;
            bytes = std::min(bytes, available[d] - request[d]);
        }
        return int(bytes / block_bytes);
    }
    int capacity() const { return capacity(voice); }
    int device_blocks(int d) const {
        const auto room = available[d] - std::min(voice[d], available[d]);
        return int((ceiling ? std::min(ceiling, room) : room) / block_bytes);
    }
};

enum class Result { ready, wait, too_large, no_memory };

// Backing::map must either map and clear one array page or leave it unmapped.
// Backing::unmap must succeed or fail closed. The caller drains GPU work first.
template<int Sessions, int Arrays, class Backing>
struct Pool {
    Budget budget;
    Backing backing;
    std::array<int, Sessions> mapped{};

    int used() const {
        int total = 0;
        for (int n : mapped) total += n;
        return total;
    }
    int active(const bool *busy) const {
        int total = 0;
        for (int s = 0; s < Sessions; ++s) if (busy[s]) total += mapped[s];
        return total;
    }
    Result check(int want, const bool *busy) const {
        const int cap = budget.capacity();
        if (want > cap) {
            if (want > budget.solo_blocks) return Result::too_large;
            return active(busy) == 0 ? Result::ready : Result::wait;
        }
        if (want + active(busy) > cap) return Result::wait;
        return Result::ready;
    }
    void trim(int s, int keep) {
        assert(keep >= 0);
        while (mapped[s] > keep) {
            const int b = --mapped[s];
            for (int d = 0; d < 2; ++d)
                for (int a = 0; a < Arrays; ++a) backing.unmap(d, s, a, b);
        }
    }
    // Only idle lanes can be evicted. The caller supplies Muse's existing
    // host parking operation. Never discard the chosen lane's own prefix.
    template<class Park>
    void reclaim(int max_used, int except, const bool *busy, const uint64_t *age, Park park) {
        while (used() > max_used) {
            int victim = -1;
            for (int s = 0; s < Sessions; ++s)
                if (!busy[s] && s != except && mapped[s] && (victim < 0 || age[s] < age[victim]))
                    victim = s;
            assert(victim >= 0);
            park(victim);
            trim(victim, 0);
        }
    }
    template<class Park>
    Result grant(int s, int want, const bool *busy, const uint64_t *age, Park park) {
        assert(!busy[s] && want > 0);
        const Result possible = check(want, busy);
        if (possible != Result::ready) return possible;
        const int old = mapped[s];
        if (want <= old) return Result::ready;  // shrink only after resume() truncates history
        // A solo grant evicts every other idle lane before mapping its first host page.
        reclaim(std::max(want, budget.capacity()) - (want - old), s, busy, age, park);
        while (mapped[s] < want) {
            const int b = mapped[s];
            for (int i = 0; i < 2 * Arrays; ++i) {
                if (backing.map(i / Arrays, s, i % Arrays, b)) continue;
                while (i > 0) {
                    --i;
                    backing.unmap(i / Arrays, s, i % Arrays, b);
                }
                trim(s, old);
                return Result::no_memory;
            }
            ++mapped[s];
        }
        return Result::ready;
    }
    // Absolute per-GPU hold. Reductions require the speech worker to have
    // already released that memory. No reservation can interrupt a live turn.
    template<class Park>
    bool reserve(Bytes request, const bool *busy, const uint64_t *age, Park park) {
        const int cap = budget.capacity(request);
        if (cap < 1 || active(busy) > cap) return false;
        reclaim(cap, -1, busy, age, park);
        budget.voice = request;
        return true;
    }
};
} // namespace muse_kv
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

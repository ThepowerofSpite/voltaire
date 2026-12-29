// Run on any C++17 host. No CUDA dependency.
#include "elastic.hpp"
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace muse_kv;

struct FakePages {
    int fail_after = -1;
    std::set<std::array<int,4>> pages;
    bool map(int d, int s, int a, int b) {
        if (fail_after == 0) return false;
        if (fail_after > 0) --fail_after;
        const bool inserted = pages.insert({d,s,a,b}).second;
        assert(inserted);
        return true;
    }
    void unmap(int d, int s, int a, int b) {
        const auto n = pages.erase({d,s,a,b});
        assert(n == 1);
    }
};

using TestPool = Pool<4,26,FakePages>;
static TestPool make_pool(int blocks) {
    TestPool p{};
    p.budget.block_tokens = 8192;
    p.budget.block_bytes = 52 * MiB;
    p.budget.available = {(blocks + 2) * 52 * MiB, blocks * 52 * MiB};
    return p;
}

int main() {
    bool busy[4]{};
    uint64_t age[4] = {4, 1, 2, 3};
    std::vector<int> parked;
    auto park = [&](int s) { assert(!busy[s]); parked.push_back(s); };
    {
        auto q = make_pool(61);
        bool live[4]{};
        auto noop = [](int) {};
        int full = q.budget.blocks(1048576);
        assert(full == 129 && q.check(full, live) == Result::too_large);
        q.budget.solo_blocks = full;
        assert(q.budget.device_blocks(0) == 63 && q.budget.device_blocks(1) == 61);
        assert(q.grant(0, 7, live, age, noop) == Result::ready);
        live[0] = true;
        assert(q.grant(1, full, live, age, noop) == Result::wait);
        live[0] = false;
        assert(q.grant(1, full, live, age, noop) == Result::ready);
        assert(q.used() == full && q.mapped[0] == 0);
        live[1] = true;
        assert(q.check(1, live) == Result::wait && q.check(full + 1, live) == Result::too_large);
        live[1] = false;
        assert(q.grant(2, 6, live, age, noop) == Result::ready);
        assert(q.used() == 6 && q.mapped[1] == 0);
        q.backing.fail_after = 62 * 52 + 3;
        assert(q.grant(2, full, live, age, noop) == Result::no_memory);
        assert(q.used() == 6 && q.backing.pages.size() == 6 * 52);
    }
    auto p = make_pool(59);
    auto &b = p.budget;
    assert(b.blocks(0) == 0 && b.blocks(1) == 1);
    assert(b.blocks(8192 - guard) == 1 && b.blocks(8193 - guard) == 2);
    assert(b.blocks(131072) == 17 && b.blocks(262144) == 33);
    assert(b.capacity() == 59 && b.capacity({104*MiB,0}) == 59);
    assert(b.capacity({0,1024*MiB}) == 39);
    assert(b.capacity({0,4096*MiB}) == -1);
    b.ceiling = 10 * 52 * MiB;
    assert(b.capacity() == 10);
    b.ceiling = 0;
    for (int s = 0; s < 4; ++s) {
        int want = b.blocks((s ? 52 : 212) * 1024);
        assert(p.grant(s, want, busy, age, park) == Result::ready);
        busy[s] = true;
    }
    assert(p.used() == 48 && parked.empty());
    assert(!p.reserve({0,1024*MiB}, busy, age, park));
    assert(b.capacity() == 59 && p.used() == 48 && parked.empty());
    busy[1] = busy[3] = false;
    assert(p.reserve({0,1024*MiB}, busy, age, park));
    assert((parked == std::vector<int>{1,3}));
    assert(b.capacity() == 39 && p.used() == 34);
    assert(p.check(6, busy) == Result::wait);
    assert(p.check(40, busy) == Result::too_large);
    assert(p.reserve({0,0}, busy, age, park));
    assert(p.check(6, busy) == Result::ready);
    busy[0] = busy[2] = false;

    // Inject OOM at every array on either card, including failure on a
    // second new block. Existing mappings must remain intact.
    for (int i = 0; i < 104; ++i) {
        auto q = make_pool(4);
        assert(q.grant(0, 1, busy, age, park) == Result::ready);
        auto before = q.backing.pages;
        q.backing.fail_after = i;
        assert(q.grant(0, 3, busy, age, park) == Result::no_memory);
        assert(q.backing.pages == before && q.mapped[0] == 1 && q.used() == 1);
    }

    // Repeated turns, early EOS, cancellations, pressure and voice starts.
    std::mt19937 random(713);
    auto q = make_pool(20);
    for (int i = 0; i < 5000; ++i) {
        const int s = random() % 4;
        if (random() % 5 == 0) {
            Bytes next{(random()%26)*52*MiB, (random()%26)*52*MiB};
            const auto old = q.budget.voice;
            auto expected = q.budget.capacity(next);
            bool possible = expected >= 1 && expected >= q.active(busy);
            assert(q.reserve(next, busy, age, park) == possible);
            assert(q.budget.voice == (possible ? next : old));
        } else if (busy[s]) {
            busy[s] = false;
            q.trim(s, random() % (q.mapped[s] + 1));
        } else {
            int count = 1 + random() % 17;
            auto status = q.grant(s, count, busy, age, park);
            if (status == Result::ready) {
                q.trim(s, count);
                busy[s] = true;
                age[s] = 10 + i;
            }
        }
        assert(q.used() <= q.budget.capacity());
        assert(q.backing.pages.size() == size_t(52 * q.used()));
        for (auto &item : q.backing.pages)
            assert(item[3] < q.mapped[item[1]]);
    }
    for (int s = 0; s < 4; ++s) q.trim(s, 0);
    assert(q.backing.pages.empty());
    std::puts("PASS Muse KV boundaries, pressure, 104 allocation failures and 5000 scheduler steps");
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.

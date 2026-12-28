#include "session_cache.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace muse;

namespace {

struct CopyCall {
    bool local = false;
    int start = 0;
    int count = 0;
    bool restore = false;
};

struct FakeTransfer {
    static constexpr size_t kGlobalBytesPerTok = 4;
    static constexpr size_t kLocalBytesPerTok = 8;

    std::vector<uint8_t> global_kv;
    std::vector<uint8_t> local_kv;
    std::vector<uint8_t> expected_global;
    std::vector<uint8_t> expected_local;
    std::vector<CopyCall> calls;
    int fail_after = -1; // >= 0: throw on call index == fail_after

    static uint8_t pattern(bool local, int pos, size_t byte_off, uint32_t tag) {
        uint32_t v = static_cast<uint32_t>(pos) * 2654435761u ^
                     static_cast<uint32_t>(byte_off) * 40503u ^ tag ^ (local ? 0xA5u : 0x5Au);
        return static_cast<uint8_t>((v ^ (v >> 8) ^ (v >> 16)) & 0xFFu);
    }

    void populate(int total_tokens, uint32_t tag) {
        const size_t gsz = static_cast<size_t>(total_tokens) * kGlobalBytesPerTok;
        const size_t lsz = static_cast<size_t>(total_tokens) * kLocalBytesPerTok;
        global_kv.resize(gsz);
        local_kv.resize(lsz);
        for (int pos = 0; pos < total_tokens; ++pos) {
            for (size_t b = 0; b < kGlobalBytesPerTok; ++b)
                global_kv[static_cast<size_t>(pos) * kGlobalBytesPerTok + b] =
                    pattern(false, pos, b, tag);
            for (size_t b = 0; b < kLocalBytesPerTok; ++b)
                local_kv[static_cast<size_t>(pos) * kLocalBytesPerTok + b] = pattern(true, pos, b, tag);
        }
        expected_global = global_kv;
        expected_local = local_kv;
    }

    void clear_device() {
        std::fill(global_kv.begin(), global_kv.end(), uint8_t{0});
        std::fill(local_kv.begin(), local_kv.end(), uint8_t{0});
    }

    void reset_calls() { calls.clear(); }

    size_t saved_tokens(bool local) const {
        size_t total = 0;
        for (const auto &c : calls)
            if (c.local == local && !c.restore)
                total += static_cast<size_t>(c.count);
        return total;
    }

    size_t restored_tokens(bool local) const {
        size_t total = 0;
        for (const auto &c : calls)
            if (c.local == local && c.restore)
                total += static_cast<size_t>(c.count);
        return total;
    }

    size_t bytes(bool local, int count) const {
        return static_cast<size_t>(count) * (local ? kLocalBytesPerTok : kGlobalBytesPerTok);
    }

    void copy(bool local, int absolute_start, int count, void *host, bool restore) {
        if (fail_after >= 0 && static_cast<int>(calls.size()) == fail_after)
            throw std::runtime_error("injected transfer failure");
        assert(absolute_start >= 0 && count >= 0);
        calls.push_back(CopyCall{local, absolute_start, count, restore});

        const size_t stride = local ? kLocalBytesPerTok : kGlobalBytesPerTok;
        auto &buf = local ? local_kv : global_kv;
        const size_t off = static_cast<size_t>(absolute_start) * stride;
        const size_t len = static_cast<size_t>(count) * stride;
        assert(off + len <= buf.size());
        if (len == 0)
            return;
        assert(host != nullptr);
        if (restore)
            std::memcpy(buf.data() + off, host, len);
        else
            std::memcpy(host, buf.data() + off, len);
    }
};

std::vector<int> make_ids(int n, int base = 0) {
    std::vector<int> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        ids[static_cast<size_t>(i)] = (base + i) % vocab;
    return ids;
}

SessionCache::State make_state(const PrefixKey &key, const std::vector<int> &ids,
                               const std::vector<int> &schedule, uint64_t rng, uint64_t seed,
                               std::vector<float> logits = {1.5f, -2.5f}, bool initialized = true) {
    int max_chunk = 1;
    for (int s : schedule)
        max_chunk = std::max(max_chunk, s);
    Plan plan(std::max(8192, static_cast<int>(ids.size()) + 16), std::min(512, max_chunk));
    PrefixState prefix(plan);
    assert(prefix.prepare(key, ids) == 0);
    size_t off = 0;
    for (int s : schedule) {
        prefix.forward(std::span<const int>(ids).subspan(off, static_cast<size_t>(s)),
                       [](int, std::span<const int>) { return true; });
        off += static_cast<size_t>(s);
    }
    assert(off == ids.size());
    return SessionCache::State{prefix, std::move(logits), rng, seed, initialized, 0, {}, {}};
}

void test_validation_and_gating() {
    auto reject_ctor = [](size_t budget, int max_s, int block, int min_t) {
        try {
            SessionCache c(budget, max_s, block, min_t);
            (void)c;
            assert(false);
        } catch (const std::invalid_argument &) {
        }
    };
    reject_ctor(1024, 0, 64, 1);
    reject_ctor(1024, 4, 0, 1);
    reject_ctor(1024, 4, 64, -1);

    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    const PrefixKey bad_key{"", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 4, 64, 32);
    FakeTransfer t;
    auto ids = make_ids(64);
    t.populate(64, 1);

    try {
        cache.save("ws", "s1", bad_key, make_state(key, ids, {64}, 1, 2), t);
        assert(false);
    } catch (const std::invalid_argument &) {
    }
    try {
        (void)cache.restore("ws", bad_key, ids, t);
        assert(false);
    } catch (const std::invalid_argument &) {
    }

    // Greedy prompts have no RNG state.
    cache.save("ws", "s1", key, make_state(key, ids, {64}, 1, 2, {1.f}, false), t);
    assert(cache.restore("ws", key, ids, t));
    cache.clear();
    auto no_logits = make_state(key, ids, {64}, 1, 2);
    no_logits.prefix.discard_logits();
    no_logits.logits.clear();
    cache.save("ws", "s1", key, no_logits, t);
    assert(!cache.restore("ws", key, ids, t));
    assert(cache.restore("ws", key, make_ids(65), t));
    cache.clear();
    t.reset_calls();

    // Shorter than min_tokens is ignored.
    auto short_ids = make_ids(31);
    cache.save("ws", "s1", key, make_state(key, short_ids, {31}, 1, 2), t);
    assert(cache.used() == 0 && t.calls.empty());

    // Serving a shared prefix must prefer a session's own sampler state.
    cache.save("ws", "a", key, make_state(key, ids, {64}, 1, 2), t);
    cache.save("ws", "b", key, make_state(key, ids, {32, 32}, 3, 4), t);
    assert(cache.matched("ws", key, make_ids(100)) == 64);
    assert(cache.restore("ws", key, ids, t, "a")->rng == 1);
    assert(cache.restore("ws", key, ids, t, "b")->rng == 3);
    PrefixKey other = key;
    other.arithmetic = "grouped-adaptive";
    assert(!cache.restore("ws", other, ids, t));
#ifdef MUSE_LZ4
    SessionCache packed(1 << 20, 2, 512, 1, true), native(1 << 20, 2, 512, 1);
    auto many = make_ids(512);
    t.populate(512, 1);
    t.clear_device();
    packed.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    native.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    assert(packed.used() < native.used());
    t.populate(512, 2);
    assert(packed.restore("ws", key, many, t));
    for (auto byte : t.global_kv)
        assert(!byte);
    for (auto byte : t.local_kv)
        assert(!byte);
    packed.clear();
    assert(packed.used() == 0);
#endif
    // Empty prompt restore returns nullopt.
    assert(!cache.restore("ws", key, {}, t).has_value());
}

void test_local_window_2048_and_roundtrip(int total) {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    int kept = std::min(total, window);
    int local_start = total - kept;
    constexpr int block = 256;

    auto ids = make_ids(total);
    std::vector<int> sched;
    for (int rem = total; rem > 0;) {
        int step = std::min(256, rem);
        sched.push_back(step);
        rem -= step;
    }

    FakeTransfer t;
    t.populate(total, 0x1234u);

    SessionCache cache(16 << 20, 4, block, 1);
    cache.save("ws", "s1", key, make_state(key, ids, sched, 99, 777, {3.0f, 4.0f}), t);

    assert(t.saved_tokens(false) == static_cast<size_t>(total));
    assert(t.saved_tokens(true) == static_cast<size_t>(kept));
    for (const auto &c : t.calls) {
        if (c.local && !c.restore)
            assert(c.start >= local_start && c.start + c.count <= total);
    }
    assert(cache.used() > t.bytes(false, total) + t.bytes(true, kept));

    t.clear_device();
    t.reset_calls();
    auto restored = cache.restore("ws", key, ids, t);
    assert(restored.has_value());
    assert(restored->initialized);
    assert(restored->rng == 99 && restored->seed == 777);
    assert(restored->logits.size() == 2 && restored->logits[0] == 3.0f && restored->logits[1] == 4.0f);
    assert(restored->prefix.position() == total);
    assert(restored->prefix.has_logits());
    assert(restored->prefix.ids() == ids);
    assert(restored->prefix.schedule() == sched);
    assert(restored->prefix.prepare(key, ids) == total);

    assert(t.restored_tokens(false) == static_cast<size_t>(total));
    assert(t.restored_tokens(true) == static_cast<size_t>(kept));
    for (const auto &c : t.calls) {
        if (c.local && c.restore)
            assert(c.start >= local_start && c.start + c.count <= total);
    }
    assert(t.global_kv == t.expected_global);
    const size_t loff = static_cast<size_t>(local_start) * FakeTransfer::kLocalBytesPerTok;
    assert(std::memcmp(t.local_kv.data() + loff, t.expected_local.data() + loff,
                       static_cast<size_t>(kept) * FakeTransfer::kLocalBytesPerTok) == 0);
    // Tokens before the local window must remain untouched (zeroed).
    for (size_t i = 0; i < loff; ++i)
        assert(t.local_kv[i] == 0);
}

void test_shared_delta_blocks_schedule_and_history() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 8, 64, 1);

    auto ids_a = make_ids(256);
    auto ids_b = make_ids(300);
    FakeTransfer t;
    t.populate(300, 0x11u);

    // Save A: [0..256), schedule {128, 128}.
    cache.save("ws", "sA", key, make_state(key, ids_a, {128, 128}, 1, 1), t);
    const size_t used_a = cache.used();
    assert(used_a > t.bytes(false, 256) + t.bytes(true, 256));

    // Save B extending A: [0..300), schedule {128, 128, 44}.
    // Blocks [0..256) are completely shared and must NOT be re-copied.
    t.reset_calls();
    cache.save("ws", "sB", key, make_state(key, ids_b, {128, 128, 44}, 2, 2), t);
    assert(t.saved_tokens(false) == 44);
    assert(t.saved_tokens(true) == 44);
    assert(cache.used() > used_a + t.bytes(false, 44) + t.bytes(true, 44));
    const size_t used_ab = cache.used();

    // Save C: exact same ids [0..256) as A, DIFFERENT schedule {64, 64, 64, 64}.
    // Must NOT share any blocks with A.
    t.reset_calls();
    cache.save("ws", "sC", key, make_state(key, ids_a, {64, 64, 64, 64}, 3, 3), t);
    assert(t.saved_tokens(false) == 256);
    assert(t.saved_tokens(true) == 256);
    assert(cache.used() > used_ab + t.bytes(false, 256) + t.bytes(true, 256));
    const size_t used_abc = cache.used();

    // Save D: same ids [0..256), schedule {128, 64, 64}.
    // First 128 tokens share schedule prefix {128} with A; last 128 differ.
    t.reset_calls();
    cache.save("ws", "sD", key, make_state(key, ids_a, {128, 64, 64}, 4, 4), t);
    assert(t.saved_tokens(false) == 128);
    assert(t.saved_tokens(true) == 128);
    assert(cache.used() > used_abc + t.bytes(false, 128) + t.bytes(true, 128));
    const size_t used_abcd = cache.used();

    // Save E: differs at index 0, matches [128..256), same schedule as A.
    // Must NOT share any block with A because history prefix differs.
    auto ids_e = ids_a;
    ids_e[0] = 9999;
    t.reset_calls();
    cache.save("ws", "sE", key, make_state(key, ids_e, {128, 128}, 5, 5), t);
    assert(t.saved_tokens(false) == 256);
    assert(t.saved_tokens(true) == 256);
    assert(cache.used() > used_abcd + t.bytes(false, 256) + t.bytes(true, 256));

    // Straddling forward chunk: chunk [0, 100) covers block [0, 64).
    // Two histories with matching [0, 64) but differing [64, 100) must NOT share.
    SessionCache straddle_cache(1 << 20, 4, 64, 1);
    auto s1 = make_ids(100);
    auto s2 = s1;
    s2[99] = 4242;
    t.reset_calls();
    straddle_cache.save("ws", "x1", key, make_state(key, s1, {100}, 1, 1), t);
    const size_t straddle_u1 = straddle_cache.used();
    t.reset_calls();
    straddle_cache.save("ws", "x2", key, make_state(key, s2, {100}, 2, 2), t);
    assert(t.saved_tokens(false) == 100);
    assert(straddle_cache.used() == straddle_u1 * 2);
}

void test_radix_longest_prefix_and_multiple_checkpoints() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 8, 64, 1);
    FakeTransfer t;
    t.populate(320, 0x77u);

    auto ids64 = make_ids(64);
    auto ids128 = make_ids(128);
    auto ids256 = make_ids(256);
    auto branch = make_ids(128);
    for (int i = 0; i < 64; ++i)
        branch.push_back(5000 + i); // total 192

    // Multiple checkpoints inside a single session `s1`.
    cache.save("ws", "s1", key, make_state(key, ids64, {64}, 10, 1), t);
    cache.save("ws", "s1", key, make_state(key, ids128, {64, 64}, 20, 2), t);
    cache.save("ws", "s1", key, make_state(key, ids256, {64, 64, 64, 64}, 30, 3), t);
    // Branching checkpoint in `s2` forcing radix edge split.
    cache.save("ws", "s2", key, make_state(key, branch, {64, 64, 64}, 40, 4), t);

    // Shorter than smallest checkpoint -> miss.
    assert(!cache.restore("ws", key, make_ids(63), t).has_value());

    // Mid-edge mismatch -> resolves to nearest verified ancestor (128).
    auto mid_branch = make_ids(128);
    mid_branch.push_back(9999);
    auto r1 = cache.restore("ws", key, mid_branch, t);
    assert(r1 && r1->prefix.position() == 128 && r1->rng == 20);

    // Matches branch exactly with trailing prompt tokens.
    auto branch_ext = branch;
    branch_ext.push_back(777);
    auto r2 = cache.restore("ws", key, branch_ext, t);
    assert(r2 && r2->prefix.position() == 192 && r2->rng == 40);

    // Matches longest checkpoint in s1.
    auto ext256 = ids256;
    ext256.push_back(888);
    auto r3 = cache.restore("ws", key, ext256, t);
    assert(r3 && r3->prefix.position() == 256 && r3->rng == 30);

    // Exact match on intermediate checkpoint 64.
    auto r4 = cache.restore("ws", key, ids64, t);
    assert(r4 && r4->prefix.position() == 64 && r4->rng == 10);

    // Workspace isolation.
    assert(!cache.restore("other-ws", key, ids256, t).has_value());

    // PrefixKey isolation (including adapter differences).
    auto with_adapter = key;
    with_adapter.adapter = AdapterKey{"rev", "sha", "fp32-v1", 0.5f};
    assert(!cache.restore("ws", with_adapter, ids256, t).has_value());
    auto other_kv = key;
    other_kv.kv_layout = "fp16";
    assert(!cache.restore("ws", other_kv, ids256, t).has_value());

    // Duplicate save replaces metadata without growing used().
    const size_t before_dup = cache.used();
    t.reset_calls();
    cache.save("ws", "s1", key, make_state(key, ids128, {64, 64}, 200, 20, {9.f}), t);
    assert(cache.used() + sizeof(float) == before_dup && t.calls.empty());
    auto r_dup = cache.restore("ws", key, mid_branch, t);
    assert(r_dup && r_dup->rng == 200 && r_dup->seed == 20 && r_dup->logits.size() == 1 &&
           r_dup->logits[0] == 9.f);
}

void test_lru_budget_shared_eviction_and_clear() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    FakeTransfer t;
    t.populate(256, 0x33u);

    auto a = make_ids(64, 0);
    auto b = make_ids(64, 100);
    auto c = make_ids(64, 200);

    // 1. max_sessions LRU promotion via restore.
    {
        SessionCache cache(1 << 20, 2, 64, 1);
        cache.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        cache.save("ws", "s2", key, make_state(key, b, {64}, 2, 2), t);
        // Touch s1 so s2 becomes LRU.
        assert(cache.restore("ws", key, a, t).has_value());
        cache.save("ws", "s3", key, make_state(key, c, {64}, 3, 3), t);
        assert(cache.evictions() == 1);
        assert(cache.restore("ws", key, a, t).has_value());
        assert(!cache.restore("ws", key, b, t).has_value());
        assert(cache.restore("ws", key, c, t).has_value());
    }

    // 2. Byte budget eviction and oversized-entry rejection.
    {
        SessionCache probe(1 << 20, 1, 64, 1);
        probe.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        const size_t one_cp = probe.used();
        SessionCache cache(one_cp * 2, 10, 64, 1);
        cache.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        cache.save("ws", "s2", key, make_state(key, b, {64}, 2, 2), t);
        assert(cache.used() == one_cp * 2 && cache.evictions() == 0);

        // Oversized checkpoint must NOT evict existing sessions.
        auto big = make_ids(2048, 500);
        cache.save("ws", "big", key, make_state(key, big, {512, 512, 512, 512}, 9, 9), t);
        assert(cache.used() == one_cp * 2 && cache.evictions() == 0);
        assert(cache.restore("ws", key, a, t).has_value());
        assert(cache.restore("ws", key, b, t).has_value());

        // Adding a 3rd fitting checkpoint evicts oldest (a, since b was restored last).
        cache.save("ws", "s3", key, make_state(key, c, {64}, 3, 3), t);
        assert(cache.used() <= one_cp * 2 && cache.evictions() == 1);
        assert(!cache.restore("ws", key, a, t).has_value());
        assert(cache.restore("ws", key, b, t).has_value());
        assert(cache.restore("ws", key, c, t).has_value());
    }

    // 3. Shared block survival on eviction and selective clear().
    {
        SessionCache cache(1 << 20, 8, 64, 1);
        auto base = make_ids(64);
        auto ext = make_ids(128);
        cache.save("ws1", "s1", key, make_state(key, base, {64}, 1, 1), t);
        cache.save("ws1", "s2", key, make_state(key, ext, {64, 64}, 2, 2), t);
        cache.save("ws2", "s1", key, make_state(key, ext, {64, 64}, 3, 3), t);

        const size_t full_used = cache.used();
        assert(full_used > t.bytes(false, 128) + t.bytes(true, 128));

        // Removing (ws1, s1) keeps shared [0..64) blocks alive.
        cache.clear("ws1", "s1");
        assert(cache.used() < full_used);
        assert(cache.evictions() == 0);
        assert(cache.restore("ws1", key, ext, t).has_value());

        // Removing all of ws1 keeps ws2 and its isolated blocks alive.
        cache.clear("ws1");
        assert(cache.used() < full_used / 2);
        assert(!cache.restore("ws1", key, ext, t).has_value());
        assert(cache.restore("ws2", key, ext, t).has_value());

        // Full clear zeroes used() without incrementing evictions().
        cache.clear();
        assert(cache.used() == 0 && cache.evictions() == 0);
        assert(!cache.restore("ws2", key, ext, t).has_value());
    }
}

void test_transfer_exception_safety() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 4, 64, 1);
    FakeTransfer t;
    t.populate(128, 0x55u);

    auto ids1 = make_ids(64);
    auto ids2 = make_ids(128, 500);
    cache.save("ws", "s1", key, make_state(key, ids1, {64}, 1, 1), t);
    const size_t used_before = cache.used();

    t.reset_calls();
    t.fail_after = 1; // fail midway through saving s2
    try {
        cache.save("ws", "s2", key, make_state(key, ids2, {64, 64}, 2, 2), t);
        assert(false);
    } catch (const std::runtime_error &) {
    }
    assert(cache.used() == used_before && cache.evictions() == 0);
    assert(!cache.restore("ws", key, ids2, t).has_value());

    t.reset_calls();
    t.fail_after = 0; // fail during restore
    try {
        (void)cache.restore("ws", key, ids1, t);
        assert(false);
    } catch (const std::runtime_error &) {
    }
    t.fail_after = -1;
    assert(!cache.restore("ws", key, ids1, t).has_value());
}

void test_assistant_ring_snapshot_and_isolation() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    auto make_assistant_state = [&](const std::vector<int> &ids, uint8_t fill, size_t kv_bytes) {
        SessionCache::State st = make_state(key, ids, {int(ids.size())}, 7, 13);
        st.assistant_ctx_len = int(ids.size());
        st.assistant_revision = "rev-assistant-1";
        st.assistant_kv.assign(kv_bytes, fill);
        return st;
    };

    FakeTransfer t;
    auto ids_a = make_ids(64, 0);
    auto ids_b = make_ids(64, 100);
    t.populate(256, 0x99u);

    SessionCache probe(1 << 20, 4, 64, 1);
    probe.save("ws", "base", key, make_state(key, ids_a, {64}, 7, 13), t);
    const size_t base_used = probe.used();

    const size_t ring_bytes = 4096;
    SessionCache cache(1 << 20, 4, 64, 1);
    cache.save("ws", "s1", key, make_assistant_state(ids_a, 0xABu, ring_bytes), t);
    assert(cache.used() >= base_used + ring_bytes);

    auto restored = cache.restore("ws", key, ids_a, t, "s1");
    assert(restored.has_value());
    assert(restored->assistant_ctx_len == 64);
    assert(restored->assistant_revision == "rev-assistant-1");
    assert(restored->assistant_kv.size() == ring_bytes);
    assert(restored->assistant_kv.front() == 0xABu && restored->assistant_kv.back() == 0xABu);

    // Adapter PrefixKey change must isolate the assistant ring snapshot.
    auto adapter_key = key;
    adapter_key.adapter = AdapterKey{"rev", "sha", "hip-fp32-v1", 1.0f};
    assert(!cache.restore("ws", adapter_key, ids_a, t, "s1").has_value());

    // Budget charging rejects oversized assistant rings without evicting existing entries.
    const size_t one_with_ring = cache.used();
    SessionCache tight(one_with_ring, 4, 64, 1);
    tight.save("ws", "s1", key, make_assistant_state(ids_a, 0x11u, ring_bytes), t);
    assert(tight.used() == one_with_ring && tight.evictions() == 0);
    tight.save("ws", "big", key, make_assistant_state(ids_b, 0x22u, one_with_ring), t);
    assert(tight.used() == one_with_ring && tight.evictions() == 0);
    assert(tight.restore("ws", key, ids_a, t, "s1").has_value());

    // Saving a second fitting entry evicts the LRU entry and frees its ring charge.
    SessionCache pair_budget(one_with_ring, 4, 64, 1);
    pair_budget.save("ws", "s1", key, make_assistant_state(ids_a, 0x33u, ring_bytes), t);
    pair_budget.save("ws", "s2", key, make_assistant_state(ids_b, 0x44u, ring_bytes), t);
    assert(pair_budget.evictions() == 1);
    assert(pair_budget.used() <= one_with_ring);
    assert(!pair_budget.restore("ws", key, ids_a, t, "s1").has_value());
    assert(pair_budget.restore("ws", key, ids_b, t, "s2").has_value());

    pair_budget.clear();
    assert(pair_budget.used() == 0);
}

struct FakeVramTransfer {
    static constexpr size_t kGlobalBytesPerTok = 4;
    static constexpr size_t kLocalBytesPerTok = 8;

    std::vector<uint8_t> global_kv;
    std::vector<uint8_t> local_kv;
    std::vector<uint8_t> expected_global;
    std::vector<uint8_t> expected_local;
    std::vector<uint8_t> vram_pool;
    std::shared_ptr<VramAllocator> alloc;
    std::vector<uint8_t> assistant_ring;
    std::vector<uint8_t> expected_assistant_ring;
    bool assistant_attached = false;

    size_t d2d_saves = 0, d2d_restores = 0;
    size_t pcie_saves = 0, pcie_restores = 0;
    size_t demote_calls = 0;
    size_t assistant_d2d_saves = 0, assistant_d2d_restores = 0;
    bool fail_promotion = false;
    int fail_demote_after = -1;

    explicit FakeVramTransfer(size_t pool_bytes)
        : vram_pool(pool_bytes, 0), alloc(std::make_shared<VramAllocator>(pool_bytes)) {}

    size_t vram_capacity() const { return alloc ? alloc->capacity() : 0; }
    std::shared_ptr<VramAllocator> vram_allocator() const { return alloc; }

    void populate(int total_tokens, uint32_t tag) {
        const size_t gsz = static_cast<size_t>(total_tokens) * kGlobalBytesPerTok;
        const size_t lsz = static_cast<size_t>(total_tokens) * kLocalBytesPerTok;
        global_kv.resize(gsz);
        local_kv.resize(lsz);
        for (int pos = 0; pos < total_tokens; ++pos) {
            for (size_t b = 0; b < kGlobalBytesPerTok; ++b)
                global_kv[static_cast<size_t>(pos) * kGlobalBytesPerTok + b] =
                    FakeTransfer::pattern(false, pos, b, tag);
            for (size_t b = 0; b < kLocalBytesPerTok; ++b)
                local_kv[static_cast<size_t>(pos) * kLocalBytesPerTok + b] =
                    FakeTransfer::pattern(true, pos, b, tag);
        }
        expected_global = global_kv;
        expected_local = local_kv;
    }

    void clear_device() {
        std::fill(global_kv.begin(), global_kv.end(), uint8_t{0});
        std::fill(local_kv.begin(), local_kv.end(), uint8_t{0});
        std::fill(assistant_ring.begin(), assistant_ring.end(), uint8_t{0});
    }

    size_t bytes(bool local, int count) const {
        return static_cast<size_t>(count) * (local ? kLocalBytesPerTok : kGlobalBytesPerTok);
    }

    void copy(bool local, int start, int count, void *host, bool restore) {
        BlockTransferOp op{local, start, count, host};
        copy_blocks(std::span<const BlockTransferOp>(&op, 1), restore);
    }

    void copy_blocks(std::span<const BlockTransferOp> ops, bool restore) {
        if (restore)
            ++pcie_restores;
        else
            ++pcie_saves;
        for (const auto &op : ops) {
            const size_t stride = op.local ? kLocalBytesPerTok : kGlobalBytesPerTok;
            auto &buf = op.local ? local_kv : global_kv;
            const size_t off = static_cast<size_t>(op.start) * stride;
            const size_t len = static_cast<size_t>(op.count) * stride;
            assert(off + len <= buf.size());
            if (len == 0)
                continue;
            if (restore)
                std::memcpy(buf.data() + off, op.host, len);
            else
                std::memcpy(op.host, buf.data() + off, len);
        }
    }

    void copy_device_blocks(std::span<const DeviceBlockOp> ops, bool restore, bool /*sync*/ = true) {
        if (!restore && fail_promotion)
            throw std::runtime_error("injected promotion failure");
        if (restore)
            ++d2d_restores;
        else
            ++d2d_saves;
        for (const auto &op : ops) {
            const size_t stride = op.local ? kLocalBytesPerTok : kGlobalBytesPerTok;
            auto &buf = op.local ? local_kv : global_kv;
            const size_t off = static_cast<size_t>(op.start) * stride;
            const size_t len = static_cast<size_t>(op.count) * stride;
            assert(off + len <= buf.size());
            assert(op.slab.valid() && op.slab.offset + len <= vram_pool.size());
            if (len == 0)
                continue;
            if (restore)
                std::memcpy(buf.data() + off, vram_pool.data() + op.slab.offset, len);
            else
                std::memcpy(vram_pool.data() + op.slab.offset, buf.data() + off, len);
        }
    }

    void demote_vram_to_host(VramSlab slab, void *host, size_t payload_bytes) {
        if (fail_demote_after >= 0 && static_cast<int>(demote_calls) == fail_demote_after)
            throw std::runtime_error("injected demote failure");
        assert(slab.valid() && slab.offset + payload_bytes <= vram_pool.size());
        std::memcpy(host, vram_pool.data() + slab.offset, payload_bytes);
        ++demote_calls;
    }

    bool has_assistant() const { return assistant_attached; }
    size_t assistant_bytes(int ctx_len) const {
        if (!assistant_attached || ctx_len <= 0)
            return 0;
        return static_cast<size_t>(std::min(ctx_len, 2048)) * 4u;
    }
    void copy_assistant(int ctx_len, void *host, bool restore) {
        size_t len = assistant_bytes(ctx_len);
        assert(len <= assistant_ring.size());
        if (restore)
            std::memcpy(assistant_ring.data(), host, len);
        else
            std::memcpy(host, assistant_ring.data(), len);
    }
    void copy_assistant_device(int ctx_len, VramSlab slab, bool restore, bool /*sync*/ = true) {
        size_t len = assistant_bytes(ctx_len);
        assert(len <= assistant_ring.size() && slab.valid() &&
               slab.offset + len <= vram_pool.size());
        if (restore) {
            std::memcpy(assistant_ring.data(), vram_pool.data() + slab.offset, len);
            ++assistant_d2d_restores;
        } else {
            std::memcpy(vram_pool.data() + slab.offset, assistant_ring.data(), len);
            ++assistant_d2d_saves;
        }
    }
};

void test_failed_shared_promotion() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    FakeVramTransfer t(768);
    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());
    const auto ids = make_ids(64, 0);
    t.populate(64, 1);
    const auto global = t.global_kv, local = t.local_kv;
    for (auto session : {"a", "b"})
        cache.save("ws", session, key, make_state(key, ids, {64}, 1, 1), t);
    t.populate(64, 2);
    cache.save("ws", "c", key, make_state(key, make_ids(64, 200), {64}, 2, 2), t);
    t.fail_promotion = true;
    try {
        cache.restore("ws", key, ids, t, "a");
        assert(false);
    } catch (const std::runtime_error &e) {
        assert(std::string(e.what()) == "injected promotion failure");
    }
    t.fail_promotion = false;
    t.clear_device();
    assert(cache.restore("ws", key, ids, t, "b"));
    assert(t.global_kv == global && t.local_kv == local);
    cache.clear();
    assert(cache.vram_used() == 0 && cache.used() == 0);
}

void test_logits_host_fallback() {
    struct Transfer : FakeVramTransfer {
        using FakeVramTransfer::FakeVramTransfer;
        size_t logits_bytes() const { return 1024; }
        void copy_logits_device(VramSlab, bool) { assert(false); }
        void demote_logits_to_host(VramSlab, void *) { assert(false); }
        void copy_logits_to_host(float *dst) { std::fill_n(dst, 256, 3.5f); }
    } t(768);
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());
    const auto ids = make_ids(64, 0);
    t.populate(64, 1);
    auto state = make_state(key, ids, {64}, 1, 1, {});
    auto no_logits = state;
    no_logits.prefix.discard_logits();
    cache.save("ws", "a", key, no_logits, t);
    const auto baseline = cache.used();
    cache.clear();
    cache.save("ws", "a", key, state, t);
    assert(cache.used() == baseline + t.logits_bytes());
    auto hit = cache.restore("ws", key, ids, t, "a");
    assert(hit && hit->logits == std::vector<float>(256, 3.5f));
}

void test_vram_pool_demote_promote_and_clear() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    // Each 64-tok session has 1 global (256 B) + 1 local (512 B) = 768 B (aligned 256 B each).
    // Pool holds 1536 B = exactly 2 sessions in L1 VRAM!
    FakeVramTransfer t(1536);
    auto ids_a = make_ids(64, 0);
    auto ids_b = make_ids(64, 200);
    auto ids_c = make_ids(64, 400);

    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());

    // 1. Save A and B -> both fit in L1 VRAM with zero PCIe!
    t.populate(64, 0xA1u);
    auto exp_a_g = t.global_kv, exp_a_l = t.local_kv;
    cache.save("ws1", "a", key, make_state(key, ids_a, {64}, 1, 1), t);
    t.populate(64, 0xB2u);
    auto exp_b_g = t.global_kv, exp_b_l = t.local_kv;
    cache.save("ws1", "b", key, make_state(key, ids_b, {64}, 2, 2), t);
    assert(cache.vram_used() == 1536);
    assert(t.d2d_saves == 2 && t.pcie_saves == 0 && cache.demotions() == 0);

    // Hit A in L1 -> pure D2D, zero PCIe!
    t.clear_device();
    auto ra = cache.restore("ws1", key, ids_a, t, "a");
    assert(ra && ra->rng == 1 && t.global_kv == exp_a_g && t.local_kv == exp_a_l);
    assert(cache.vram_hits() == 1 && cache.ram_hits() == 0 && t.pcie_restores == 0);

    // 2. Save C -> L1 full, demotes LRU (B, since A was just touched!) to L2 Host RAM.
    t.populate(64, 0xC3u);
    auto exp_c_g = t.global_kv, exp_c_l = t.local_kv;
    cache.save("ws2", "c", key, make_state(key, ids_c, {64}, 3, 3), t);
    assert(cache.demotions() >= 1);
    assert(cache.vram_used() <= 1536);

    // 3. Restore B from L2 -> succeeds byte-exact AND promotes B back into L1 (demoting A)!
    t.clear_device();
    size_t d2d_saves_before = t.d2d_saves;
    auto rb = cache.restore("ws1", key, ids_b, t, "b");
    assert(rb && rb->rng == 2 && t.global_kv == exp_b_g && t.local_kv == exp_b_l);
    assert(cache.ram_hits() == 1 && t.pcie_restores == 1 && t.d2d_saves > d2d_saves_before);

    // Verify A (now in L2) is still byte-exact too!
    t.clear_device();
    auto ra2 = cache.restore("ws1", key, ids_a, t, "a");
    assert(ra2 && ra2->rng == 1 && t.global_kv == exp_a_g && t.local_kv == exp_a_l);

    // 4. Selective clear frees only target workspace's L1 slabs.
    cache.clear("ws1");
    assert(!cache.restore("ws1", key, ids_a, t, "a").has_value());
    assert(!cache.restore("ws1", key, ids_b, t, "b").has_value());
    t.clear_device();
    auto rc = cache.restore("ws2", key, ids_c, t, "c");
    assert(rc && rc->rng == 3 && t.global_kv == exp_c_g && t.local_kv == exp_c_l);
    cache.clear();
    assert(cache.used() == 0 && cache.vram_used() == 0);

    // 5. L1-only mode (ram_budget == 0) + Radix shared block survival.
    {
        FakeVramTransfer tv(2048);
        tv.populate(128, 0xD4u);
        auto p64 = make_ids(64, 0);
        auto p128 = make_ids(128, 0);
        SessionCache l1_only(0, 4, 64, 1, false, tv.vram_capacity());
        l1_only.save("ws", "s1", key, make_state(key, p64, {64}, 10, 1), tv);
        l1_only.save("ws", "s2", key, make_state(key, p128, {64, 64}, 20, 2), tv);
        assert(l1_only.vram_used() == 1536);
        l1_only.clear("ws", "s1");
        assert(l1_only.vram_used() == 1536); // shared [0..64) survives!
        tv.clear_device();
        auto r128 = l1_only.restore("ws", key, p128, tv, "s2");
        assert(r128 && tv.global_kv == tv.expected_global && tv.local_kv == tv.expected_local);
        assert(l1_only.vram_hits() == 1 && tv.pcie_restores == 0);
        l1_only.clear();
        assert(l1_only.vram_used() == 0);
    }

    // 6. Assistant ring stored in L1 VRAM via pure D2D.
    {
        FakeVramTransfer ta(2048);
        ta.assistant_attached = true;
        ta.populate(64, 0xE5u);
        ta.assistant_ring.assign(ta.assistant_bytes(64), 0x7Au);
        ta.expected_assistant_ring = ta.assistant_ring;
        SessionCache acache(1 << 20, 4, 64, 1, false, ta.vram_capacity());
        auto st = make_state(key, ids_a, {64}, 42, 99);
        st.assistant_ctx_len = 64;
        st.assistant_revision = "rev-a";
        acache.save("ws", "s1", key, st, ta);
        assert(ta.assistant_d2d_saves == 1);
        ta.clear_device();
        auto hit = acache.restore("ws", key, ids_a, ta, "s1");
        assert(hit && hit->assistant_ctx_len == 64 && hit->assistant_kv.empty());
        assert(ta.assistant_d2d_restores == 1 && ta.assistant_ring == ta.expected_assistant_ring);
        acache.clear();
        assert(acache.vram_used() == 0);
    }
}

} // namespace

int main() {
    test_validation_and_gating();
    for (int n : {2047, 2048, 2049, 4500, 8192, 32768, 65536, 131072})
        test_local_window_2048_and_roundtrip(n);
    test_shared_delta_blocks_schedule_and_history();
    test_radix_longest_prefix_and_multiple_checkpoints();
    test_lru_budget_shared_eviction_and_clear();
    test_transfer_exception_safety();
    test_assistant_ring_snapshot_and_isolation();
    test_failed_shared_promotion();
    test_logits_host_fallback();
    test_vram_pool_demote_promote_and_clear();
    return 0;
}

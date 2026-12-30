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

// Single unified KvTierPort test adapter covering L2 pageable RAM, bounded pinned L2 pools,
// L1 VRAM slab pools, logits VRAM + host fallback, assistant ring D2D, and deferred sync().
struct FakeKvTierAdapter {
    static constexpr size_t kGlobalBytesPerTok = 4;
    static constexpr size_t kLocalBytesPerTok = 8;

    std::vector<uint8_t> global_kv;
    std::vector<uint8_t> local_kv;
    std::vector<uint8_t> expected_global;
    std::vector<uint8_t> expected_local;
    std::vector<uint8_t> vram_pool;
    std::shared_ptr<SlabAllocator> alloc;
    std::shared_ptr<PinnedHostPool> l2_pool;
    std::vector<uint8_t> assistant_ring;
    std::vector<uint8_t> expected_assistant_ring;
    bool assistant_attached = false;

    size_t logits_byte_count = 0;
    bool allow_logits_vram = true;
    float logits_fill = 3.5f;

    std::vector<CopyCall> calls;
    int fail_after = -1;
    int fail_demote_after = -1;
    bool fail_promotion = false;

    size_t d2d_saves = 0, d2d_restores = 0;
    size_t pcie_saves = 0, pcie_restores = 0;
    size_t demote_calls = 0;
    size_t assistant_d2d_saves = 0, assistant_d2d_restores = 0;
    size_t logits_d2d_saves = 0, logits_d2d_restores = 0;
    size_t sync_calls = 0;
    size_t pinned_l2_alloc_requests = 0;

    explicit FakeKvTierAdapter(size_t vram_bytes = 0, size_t pinned_l2_bytes = 0) {
        if (vram_bytes > 0) {
            vram_pool.assign(vram_bytes, 0);
            alloc = std::make_shared<SlabAllocator>(vram_bytes);
        }
        if (pinned_l2_bytes > 0) {
            auto buf = std::make_shared<std::vector<uint8_t>>(pinned_l2_bytes, 0);
            l2_pool = std::make_shared<PinnedHostPool>();
            l2_pool->alloc = std::make_shared<SlabAllocator>(pinned_l2_bytes);
            l2_pool->base = buf->data();
            l2_pool->bytes = pinned_l2_bytes;
            l2_pool->backing = std::move(buf);
        }
    }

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
                local_kv[static_cast<size_t>(pos) * kLocalBytesPerTok + b] =
                    pattern(true, pos, b, tag);
        }
        expected_global = global_kv;
        expected_local = local_kv;
    }

    void clear_device() {
        std::fill(global_kv.begin(), global_kv.end(), uint8_t{0});
        std::fill(local_kv.begin(), local_kv.end(), uint8_t{0});
        std::fill(assistant_ring.begin(), assistant_ring.end(), uint8_t{0});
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

    // KvTierPort interface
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
            if (fail_after >= 0 && static_cast<int>(calls.size()) == fail_after)
                throw std::runtime_error("injected transfer failure");
            assert(op.start >= 0 && op.count >= 0);
            calls.push_back(CopyCall{op.local, op.start, op.count, restore});
            const size_t stride = op.local ? kLocalBytesPerTok : kGlobalBytesPerTok;
            auto &buf = op.local ? local_kv : global_kv;
            const size_t off = static_cast<size_t>(op.start) * stride;
            const size_t len = static_cast<size_t>(op.count) * stride;
            assert(off + len <= buf.size());
            if (len == 0)
                continue;
            assert(op.host != nullptr);
            if (restore)
                std::memcpy(buf.data() + off, op.host, len);
            else
                std::memcpy(op.host, buf.data() + off, len);
        }
    }

    size_t vram_capacity() const { return alloc ? alloc->capacity() : 0; }
    std::shared_ptr<SlabAllocator> vram_allocator() const { return alloc; }

    void copy_device_blocks(std::span<const DeviceBlockOp> ops, bool restore, bool do_sync = true) {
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
        if (do_sync)
            sync();
    }

    void demote_vram_to_host(Slab slab, void *host, size_t payload_bytes) {
        if (fail_demote_after >= 0 && static_cast<int>(demote_calls) == fail_demote_after)
            throw std::runtime_error("injected demote failure");
        assert(slab.valid() && slab.offset + payload_bytes <= vram_pool.size());
        std::memcpy(host, vram_pool.data() + slab.offset, payload_bytes);
        ++demote_calls;
    }

    std::shared_ptr<PinnedHostPool> pinned_l2_pool() {
        ++pinned_l2_alloc_requests;
        return l2_pool;
    }

    size_t logits_bytes() const { return logits_byte_count; }
    void copy_logits_device(Slab slab, bool restore, bool = false) {
        assert(allow_logits_vram);
        assert(slab.valid() && slab.offset + logits_byte_count <= vram_pool.size());
        if (restore)
            ++logits_d2d_restores;
        else
            ++logits_d2d_saves;
    }
    void demote_logits_to_host(Slab, void *host) {
        assert(allow_logits_vram);
        std::fill_n(static_cast<float *>(host), logits_byte_count / sizeof(float), logits_fill);
    }
    void copy_logits_to_host(float *dst) {
        std::fill_n(dst, logits_byte_count / sizeof(float), logits_fill);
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
    void copy_assistant_device(int ctx_len, Slab slab, bool restore, bool do_sync = true) {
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
        if (do_sync)
            sync();
    }

    void sync() { ++sync_calls; }
};
static_assert(KvTierPort<FakeKvTierAdapter>);

std::vector<int> make_ids(int n, int base = 0) {
    std::vector<int> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        ids[static_cast<size_t>(i)] = (base + i) % vocab;
    return ids;
}

SessionCache::State make_state(const PrefixKey &key, const std::vector<int> &ids,
                               const std::vector<int> &schedule, uint64_t rng, uint64_t seed,
                               std::vector<float> logits = {1.5f, -2.5f}, bool initialized = true,
                               PayloadResidency logits_res = PayloadResidency::Host) {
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
    return SessionCache::State{prefix,
                               std::move(logits),
                               rng,
                               seed,
                               initialized,
                               0,
                               {},
                               {},
                               logits_res,
                               PayloadResidency::None};
}

void test_slab_allocator_and_pinned_pool_lifetime() {
    SlabAllocator alloc(1024 + 13); // floors to 1024
    assert(alloc.capacity() == 1024 && alloc.used() == 0 && alloc.free_bytes() == 1024);

    Slab a, b, c, d;
    assert(alloc.alloc(1, a) && a.offset == 0 && a.bytes == 256);
    assert(alloc.alloc(256, b) && b.offset == 256 && b.bytes == 256);
    assert(alloc.alloc(257, c) && c.offset == 512 && c.bytes == 512);
    assert(!alloc.alloc(1, d) && !d.valid());
    assert(alloc.free_bytes() == 0);

    // Free middle, left, then right to exercise all coalescing branches.
    alloc.free(b);
    alloc.free(a);
    alloc.free(c);
    assert(alloc.used() == 0 && alloc.free_bytes() == 1024);
    assert(alloc.alloc(1024, d) && d.offset == 0 && d.bytes == 1024);
    alloc.free(d);

    // Error handling: bad alignment, out of range, double free.
    auto expect_throw = [](auto fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw);
    };
    expect_throw([&] { alloc.free(Slab{128, 256}); });
    expect_throw([&] { alloc.free(Slab{1024, 256}); });
    expect_throw([&] { alloc.free(Slab{0, 256}); });

    // PinnedHostPool backing remains alive even after FakeKvTierAdapter is destroyed.
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 4, 64, 1);
    std::shared_ptr<SlabAllocator> l2_alloc;
    const auto ids = make_ids(64, 10);
    {
        FakeKvTierAdapter temp(0, 2048);
        l2_alloc = temp.pinned_l2_pool()->alloc;
        temp.populate(64, 0x42u);
        cache.save("ws", "s1", key, make_state(key, ids, {64}, 1, 2), temp);
        assert(l2_alloc->used() == 768);
    }
    cache.clear();
    assert(l2_alloc->used() == 0);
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
    try {
        SessionCache(1024, 4, 64, 1, false, 0, 0);
        assert(false);
    } catch (const std::invalid_argument &) {
    }

    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    const PrefixKey bad_key{"", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 4, 64, 32);
    FakeKvTierAdapter t;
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

    cache.save("ws", "s1", key, make_state(key, ids, {64}, 1, 2, {1.f}, false), t);
    assert(cache.restore("ws", key, ids, t));
    cache.clear();
    auto no_logits = make_state(key, ids, {64}, 1, 2, {}, true, PayloadResidency::None);
    no_logits.prefix.discard_logits();
    cache.save("ws", "s1", key, no_logits, t);
    assert(!cache.restore("ws", key, ids, t));
    assert(cache.restore("ws", key, make_ids(65), t));
    cache.clear();
    t.reset_calls();

    auto short_ids = make_ids(31);
    cache.save("ws", "s1", key, make_state(key, short_ids, {31}, 1, 2), t);
    assert(cache.used() == 0 && t.calls.empty());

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
    // (a) Compressible non-zero patterned KV data.
    t.populate(512, 1);
    for (size_t i = 0; i < t.global_kv.size(); ++i)
        t.global_kv[i] = uint8_t(1 + ((i / 4) % 7));
    for (size_t i = 0; i < t.local_kv.size(); ++i)
        t.local_kv[i] = uint8_t(1 + ((i / 4) % 7));
    const auto expected_g = t.global_kv;
    const auto expected_l = t.local_kv;
    packed.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    native.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    assert(packed.used() < native.used());
    t.populate(512, 2);
    assert(packed.restore("ws", key, many, t));
    assert(t.global_kv == expected_g && t.local_kv == expected_l);
    packed.clear();
    assert(packed.used() == 0);
    // (b) High-entropy incompressible KV data: native fallback, byte-exact restore.
    // The pattern() hash is compressible by LZ4 (it packs to ~86% of the raw size),
    // so inject true high-entropy bytes via a deterministic PRNG instead.
    SessionCache packed2(1 << 20, 2, 512, 1, true), native2(1 << 20, 2, 512, 1);
    t.populate(512, 1);
    uint32_t rng_state = 0x9E3779B9u;
    auto next_rand = [&]() {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return uint8_t(rng_state & 0xFFu);
    };
    for (auto &byte : t.global_kv)
        byte = next_rand();
    for (auto &byte : t.local_kv)
        byte = next_rand();
    const auto expected_g2 = t.global_kv;
    const auto expected_l2 = t.local_kv;
    packed2.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    native2.save("ws", "a", key, make_state(key, many, {512}, 1, 2), t);
    assert(packed2.used() == native2.used());
    t.populate(512, 2);
    assert(packed2.restore("ws", key, many, t));
    assert(t.global_kv == expected_g2 && t.local_kv == expected_l2);
#endif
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

    FakeKvTierAdapter t;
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
    assert(restored->logits_residency == PayloadResidency::Host);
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
    const size_t loff = static_cast<size_t>(local_start) * FakeKvTierAdapter::kLocalBytesPerTok;
    assert(std::memcmp(t.local_kv.data() + loff, t.expected_local.data() + loff,
                       static_cast<size_t>(kept) * FakeKvTierAdapter::kLocalBytesPerTok) == 0);
    for (size_t i = 0; i < loff; ++i)
        assert(t.local_kv[i] == 0);
}

void test_shared_delta_blocks_schedule_and_history() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 8, 64, 1);

    auto ids_a = make_ids(256);
    auto ids_b = make_ids(300);
    FakeKvTierAdapter t;
    t.populate(300, 0x11u);

    cache.save("ws", "sA", key, make_state(key, ids_a, {128, 128}, 1, 1), t);
    const size_t used_a = cache.used();
    assert(used_a > t.bytes(false, 256) + t.bytes(true, 256));

    t.reset_calls();
    cache.save("ws", "sB", key, make_state(key, ids_b, {128, 128, 44}, 2, 2), t);
    assert(t.saved_tokens(false) == 44 && t.saved_tokens(true) == 44);
    assert(cache.used() > used_a + t.bytes(false, 44) + t.bytes(true, 44));
    const size_t used_ab = cache.used();

    t.reset_calls();
    cache.save("ws", "sC", key, make_state(key, ids_a, {64, 64, 64, 64}, 3, 3), t);
    assert(t.saved_tokens(false) == 256 && t.saved_tokens(true) == 256);
    assert(cache.used() > used_ab + t.bytes(false, 256) + t.bytes(true, 256));
    const size_t used_abc = cache.used();

    t.reset_calls();
    cache.save("ws", "sD", key, make_state(key, ids_a, {128, 64, 64}, 4, 4), t);
    assert(t.saved_tokens(false) == 128 && t.saved_tokens(true) == 128);
    assert(cache.used() > used_abc + t.bytes(false, 128) + t.bytes(true, 128));
    const size_t used_abcd = cache.used();

    auto ids_e = ids_a;
    ids_e[0] = 9999;
    t.reset_calls();
    cache.save("ws", "sE", key, make_state(key, ids_e, {128, 128}, 5, 5), t);
    assert(t.saved_tokens(false) == 256 && t.saved_tokens(true) == 256);
    assert(cache.used() > used_abcd + t.bytes(false, 256) + t.bytes(true, 256));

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
    FakeKvTierAdapter t;
    t.populate(320, 0x77u);

    auto ids64 = make_ids(64);
    auto ids128 = make_ids(128);
    auto ids256 = make_ids(256);
    auto branch = make_ids(128);
    for (int i = 0; i < 64; ++i)
        branch.push_back(5000 + i);

    cache.save("ws", "s1", key, make_state(key, ids64, {64}, 10, 1), t);
    cache.save("ws", "s1", key, make_state(key, ids128, {64, 64}, 20, 2), t);
    cache.save("ws", "s1", key, make_state(key, ids256, {64, 64, 64, 64}, 30, 3), t);
    cache.save("ws", "s2", key, make_state(key, branch, {64, 64, 64}, 40, 4), t);

    assert(!cache.restore("ws", key, make_ids(63), t).has_value());

    auto mid_branch = make_ids(128);
    mid_branch.push_back(9999);
    auto r1 = cache.restore("ws", key, mid_branch, t);
    assert(r1 && r1->prefix.position() == 128 && r1->rng == 20);

    auto branch_ext = branch;
    branch_ext.push_back(777);
    auto r2 = cache.restore("ws", key, branch_ext, t);
    assert(r2 && r2->prefix.position() == 192 && r2->rng == 40);

    auto ext256 = ids256;
    ext256.push_back(888);
    auto r3 = cache.restore("ws", key, ext256, t);
    assert(r3 && r3->prefix.position() == 256 && r3->rng == 30);

    auto r4 = cache.restore("ws", key, ids64, t);
    assert(r4 && r4->prefix.position() == 64 && r4->rng == 10);

    assert(!cache.restore("other-ws", key, ids256, t).has_value());

    auto with_adapter = key;
    with_adapter.adapter = AdapterKey{"rev", "sha", "fp32-v1", 0.5f};
    assert(!cache.restore("ws", with_adapter, ids256, t).has_value());
    auto other_kv = key;
    other_kv.kv_layout = "fp16";
    assert(!cache.restore("ws", other_kv, ids256, t).has_value());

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
    FakeKvTierAdapter t;
    t.populate(256, 0x33u);

    auto a = make_ids(64, 0);
    auto b = make_ids(64, 100);
    auto c = make_ids(64, 200);

    {
        SessionCache cache(1 << 20, 2, 64, 1);
        cache.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        cache.save("ws", "s2", key, make_state(key, b, {64}, 2, 2), t);
        assert(cache.restore("ws", key, a, t).has_value());
        cache.save("ws", "s3", key, make_state(key, c, {64}, 3, 3), t);
        assert(cache.evictions() == 1);
        assert(cache.restore("ws", key, a, t).has_value());
        assert(!cache.restore("ws", key, b, t).has_value());
        assert(cache.restore("ws", key, c, t).has_value());
    }

    {
        SessionCache probe(1 << 20, 1, 64, 1);
        probe.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        const size_t one_cp = probe.used();
        SessionCache cache(one_cp * 2, 10, 64, 1);
        cache.save("ws", "s1", key, make_state(key, a, {64}, 1, 1), t);
        cache.save("ws", "s2", key, make_state(key, b, {64}, 2, 2), t);
        assert(cache.used() == one_cp * 2 && cache.evictions() == 0);

        auto big = make_ids(2048, 500);
        cache.save("ws", "big", key, make_state(key, big, {512, 512, 512, 512}, 9, 9), t);
        assert(cache.used() == one_cp * 2 && cache.evictions() == 0);
        assert(cache.restore("ws", key, a, t).has_value());
        assert(cache.restore("ws", key, b, t).has_value());

        cache.save("ws", "s3", key, make_state(key, c, {64}, 3, 3), t);
        assert(cache.used() <= one_cp * 2 && cache.evictions() == 1);
        assert(!cache.restore("ws", key, a, t).has_value());
        assert(cache.restore("ws", key, b, t).has_value());
        assert(cache.restore("ws", key, c, t).has_value());
    }

    {
        SessionCache cache(1 << 20, 8, 64, 1);
        auto base = make_ids(64);
        auto ext = make_ids(128);
        cache.save("ws1", "s1", key, make_state(key, base, {64}, 1, 1), t);
        cache.save("ws1", "s2", key, make_state(key, ext, {64, 64}, 2, 2), t);
        cache.save("ws2", "s1", key, make_state(key, ext, {64, 64}, 3, 3), t);

        const size_t full_used = cache.used();
        assert(full_used > t.bytes(false, 128) + t.bytes(true, 128));

        cache.clear("ws1", "s1");
        assert(cache.used() < full_used && cache.evictions() == 0);
        assert(cache.restore("ws1", key, ext, t).has_value());

        cache.clear("ws1");
        assert(cache.used() < full_used / 2);
        assert(!cache.restore("ws1", key, ext, t).has_value());
        assert(cache.restore("ws2", key, ext, t).has_value());

        cache.clear();
        assert(cache.used() == 0 && cache.evictions() == 0);
        assert(!cache.restore("ws2", key, ext, t).has_value());
    }
}

void test_transfer_exception_safety() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 4, 64, 1);
    FakeKvTierAdapter t;
    t.populate(128, 0x55u);

    auto ids1 = make_ids(64);
    auto ids2 = make_ids(128, 500);
    cache.save("ws", "s1", key, make_state(key, ids1, {64}, 1, 1), t);
    const size_t used_before = cache.used();

    t.reset_calls();
    t.fail_after = 1;
    try {
        cache.save("ws", "s2", key, make_state(key, ids2, {64, 64}, 2, 2), t);
        assert(false);
    } catch (const std::runtime_error &) {
    }
    assert(cache.used() == used_before && cache.evictions() == 0);
    assert(!cache.restore("ws", key, ids2, t).has_value());

    t.reset_calls();
    t.fail_after = 0;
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
        st.assistant_residency = PayloadResidency::Host;
        return st;
    };

    FakeKvTierAdapter t;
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
    assert(restored->assistant_residency == PayloadResidency::Host);
    assert(restored->assistant_ctx_len == 64);
    assert(restored->assistant_revision == "rev-assistant-1");
    assert(restored->assistant_kv.size() == ring_bytes);
    assert(restored->assistant_kv.front() == 0xABu && restored->assistant_kv.back() == 0xABu);

    auto adapter_key = key;
    adapter_key.adapter = AdapterKey{"rev", "sha", "hip-fp32-v1", 1.0f};
    assert(!cache.restore("ws", adapter_key, ids_a, t, "s1").has_value());

    const size_t one_with_ring = cache.used();
    SessionCache tight(one_with_ring, 4, 64, 1);
    tight.save("ws", "s1", key, make_assistant_state(ids_a, 0x11u, ring_bytes), t);
    tight.save("ws", "big", key, make_assistant_state(ids_b, 0x22u, one_with_ring), t);
    assert(tight.used() == one_with_ring && tight.evictions() == 0);
    assert(tight.restore("ws", key, ids_a, t, "s1").has_value());

    SessionCache pair_budget(one_with_ring, 4, 64, 1);
    pair_budget.save("ws", "s1", key, make_assistant_state(ids_a, 0x33u, ring_bytes), t);
    pair_budget.save("ws", "s2", key, make_assistant_state(ids_b, 0x44u, ring_bytes), t);
    assert(pair_budget.evictions() == 1 && pair_budget.used() <= one_with_ring);
    assert(!pair_budget.restore("ws", key, ids_a, t, "s1").has_value());
    assert(pair_budget.restore("ws", key, ids_b, t, "s2").has_value());
    pair_budget.clear();
    assert(pair_budget.used() == 0);
}

void test_failed_shared_promotion() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    FakeKvTierAdapter t(768);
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
    FakeKvTierAdapter t(768);
    t.logits_byte_count = 1024;
    t.allow_logits_vram = false;
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());
    const auto ids = make_ids(64, 0);
    t.populate(64, 1);
    auto state = make_state(key, ids, {64}, 1, 1, {}, true, PayloadResidency::DeviceResident);
    auto no_logits = state;
    no_logits.prefix.discard_logits();
    no_logits.logits_residency = PayloadResidency::None;
    cache.save("ws", "a", key, no_logits, t);
    const auto baseline = cache.used();
    cache.clear();
    cache.save("ws", "a", key, state, t);
    assert(cache.used() == baseline + t.logits_bytes());
    auto hit = cache.restore("ws", key, ids, t, "a");
    assert(hit && hit->logits_residency == PayloadResidency::Host &&
           hit->logits == std::vector<float>(256, 3.5f));
}

void test_pinned_l2_promotion_and_deferred_sync() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    // L1 fits 1 session KV (768 B) + logits (256 B) = 1024 B; pinned L2 fits 1 session KV (768 B).
    FakeKvTierAdapter t(1024, 768);
    t.logits_byte_count = 256;
    auto l2_alloc = t.pinned_l2_pool()->alloc;
    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());
    auto ids_a = make_ids(64, 0);
    auto ids_b = make_ids(64, 200);

    // Save A (fits L1 with DeviceResident logits).
    t.populate(64, 0x11u);
    auto exp_a_g = t.global_kv, exp_a_l = t.local_kv;
    cache.save("ws", "a", key,
               make_state(key, ids_a, {64}, 1, 1, {}, true, PayloadResidency::DeviceResident), t);
    assert(t.logits_d2d_saves == 1);
    assert(l2_alloc->used() == 0);

    // Pure L1 restore MUST issue deferred t.sync() exactly once!
    t.clear_device();
    const size_t sync_before = t.sync_calls;
    auto ra = cache.restore("ws", key, ids_a, t, "a");
    assert(ra && ra->logits_residency == PayloadResidency::DeviceResident && ra->logits.empty());
    assert(t.sync_calls == sync_before + 1);
    assert(t.global_kv == exp_a_g && t.local_kv == exp_a_l);
    assert(t.logits_d2d_restores == 1);

    // Saving B demotes A's blocks into pinned L2 pool (and A's logits to host).
    t.populate(64, 0x22u);
    cache.save("ws", "b", key, make_state(key, ids_b, {64}, 2, 2), t);
    assert(l2_alloc->used() == 768 && cache.demotions() >= 1);

    // Restore A from pinned L2 -> promotes back into L1 and frees pinned L2 slab!
    t.clear_device();
    const size_t sync_before_l2 = t.sync_calls;
    auto ra2 = cache.restore("ws", key, ids_a, t, "a");
    assert(ra2 && ra2->logits_residency == PayloadResidency::Host);
    assert(t.global_kv == exp_a_g && t.local_kv == exp_a_l);
    assert(l2_alloc->used() == 0);
    // ram_ops synced, promo synced — no extra trailing deferred sync beyond promo.
    assert(t.sync_calls == sync_before_l2 + 1);

    cache.clear();
    assert(cache.vram_used() == 0 && l2_alloc->used() == 0 && cache.used() == 0);
}

void test_vram_pool_demote_promote_and_clear() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    FakeKvTierAdapter t(1536);
    auto ids_a = make_ids(64, 0);
    auto ids_b = make_ids(64, 200);
    auto ids_c = make_ids(64, 400);

    SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());

    t.populate(64, 0xA1u);
    auto exp_a_g = t.global_kv, exp_a_l = t.local_kv;
    cache.save("ws1", "a", key, make_state(key, ids_a, {64}, 1, 1), t);
    t.populate(64, 0xB2u);
    auto exp_b_g = t.global_kv, exp_b_l = t.local_kv;
    cache.save("ws1", "b", key, make_state(key, ids_b, {64}, 2, 2), t);
    assert(cache.vram_used() == 1536);
    assert(t.d2d_saves == 2 && t.pcie_saves == 0 && cache.demotions() == 0);

    t.clear_device();
    auto ra = cache.restore("ws1", key, ids_a, t, "a");
    assert(ra && ra->rng == 1 && t.global_kv == exp_a_g && t.local_kv == exp_a_l);
    assert(cache.vram_hits() == 1 && cache.ram_hits() == 0 && t.pcie_restores == 0);

    t.populate(64, 0xC3u);
    auto exp_c_g = t.global_kv, exp_c_l = t.local_kv;
    cache.save("ws2", "c", key, make_state(key, ids_c, {64}, 3, 3), t);
    assert(cache.demotions() >= 1 && cache.vram_used() <= 1536);

    t.clear_device();
    size_t d2d_saves_before = t.d2d_saves;
    auto rb = cache.restore("ws1", key, ids_b, t, "b");
    assert(rb && rb->rng == 2 && t.global_kv == exp_b_g && t.local_kv == exp_b_l);
    assert(cache.ram_hits() == 1 && t.pcie_restores == 1 && t.d2d_saves > d2d_saves_before);

    t.clear_device();
    auto ra2 = cache.restore("ws1", key, ids_a, t, "a");
    assert(ra2 && ra2->rng == 1 && t.global_kv == exp_a_g && t.local_kv == exp_a_l);

    cache.clear("ws1");
    assert(!cache.restore("ws1", key, ids_a, t, "a").has_value());
    assert(!cache.restore("ws1", key, ids_b, t, "b").has_value());
    t.clear_device();
    auto rc = cache.restore("ws2", key, ids_c, t, "c");
    assert(rc && rc->rng == 3 && t.global_kv == exp_c_g && t.local_kv == exp_c_l);
    cache.clear();
    assert(cache.used() == 0 && cache.vram_used() == 0);

    {
        FakeKvTierAdapter tv(2048);
        tv.populate(128, 0xD4u);
        auto p64 = make_ids(64, 0);
        auto p128 = make_ids(128, 0);
        SessionCache l1_only(0, 4, 64, 1, false, tv.vram_capacity());
        l1_only.save("ws", "s1", key, make_state(key, p64, {64}, 10, 1), tv);
        l1_only.save("ws", "s2", key, make_state(key, p128, {64, 64}, 20, 2), tv);
        assert(l1_only.vram_used() == 1536);
        l1_only.clear("ws", "s1");
        assert(l1_only.vram_used() == 1536);
        tv.clear_device();
        auto r128 = l1_only.restore("ws", key, p128, tv, "s2");
        assert(r128 && tv.global_kv == tv.expected_global && tv.local_kv == tv.expected_local);
        assert(l1_only.vram_hits() == 1 && tv.pcie_restores == 0);
        l1_only.clear();
        assert(l1_only.vram_used() == 0);
    }

    {
        FakeKvTierAdapter ta(2048);
        ta.assistant_attached = true;
        ta.populate(64, 0xE5u);
        ta.assistant_ring.assign(ta.assistant_bytes(64), 0x7Au);
        ta.expected_assistant_ring = ta.assistant_ring;
        SessionCache acache(1 << 20, 4, 64, 1, false, ta.vram_capacity());
        auto st = make_state(key, ids_a, {64}, 42, 99);
        st.assistant_ctx_len = 64;
        st.assistant_revision = "rev-a";
        st.assistant_residency = PayloadResidency::DeviceResident;
        acache.save("ws", "s1", key, st, ta);
        assert(ta.assistant_d2d_saves == 1);
        ta.clear_device();
        auto hit = acache.restore("ws", key, ids_a, ta, "s1");
        assert(hit && hit->assistant_ctx_len == 64 &&
               hit->assistant_residency == PayloadResidency::DeviceResident &&
               hit->assistant_kv.empty());
        assert(ta.assistant_d2d_restores == 1 && ta.assistant_ring == ta.expected_assistant_ring);
        acache.clear();
        assert(acache.vram_used() == 0);
    }
}

void test_regressions_slab_overlap_demote_and_l2_edge() {
    // 1. Mid-usage double-free and overlapping free must throw without corrupting used().
    {
        SlabAllocator alloc(1024);
        Slab a{}, b{};
        assert(alloc.alloc(256, a));
        assert(alloc.alloc(256, b));
        assert(alloc.used() == 512);
        alloc.free(a);
        assert(alloc.used() == 256);
        bool threw = false;
        try {
            alloc.free(a); // used_ (256) >= a.bytes (256), previously slipped through!
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw && alloc.used() == 256);
        threw = false;
        try {
            alloc.free(Slab{128, 256}); // overlaps free [0, 256) and live b [256, 512)
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw && alloc.used() == 256);
        alloc.free(b);
        assert(alloc.used() == 0);
    }

    // 2. fail_demote_after must not underflow used_ or leave host+VRAM attached on block.
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    {
        FakeKvTierAdapter t(768);
        SessionCache cache(1 << 20, 8, 64, 1, false, t.vram_capacity());
        t.populate(64, 0x12u);
        cache.save("ws", "a", key, make_state(key, make_ids(64, 0), {64}, 1, 1), t);
        const size_t used_before = cache.used();
        t.fail_demote_after = 0;
        t.populate(64, 0x34u);
        bool threw = false;
        try {
            cache.save("ws", "b", key, make_state(key, make_ids(64, 200), {64}, 2, 2), t);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw);
        assert(cache.used() == used_before);
        t.fail_demote_after = -1;
        cache.clear();
        assert(cache.used() == 0 && cache.vram_used() == 0);
    }

    // 3. L1 logits eviction under tight L2 budget must not livelock.
    {
        FakeKvTierAdapter t(1024);
        t.logits_byte_count = 256;
        SessionCache probe(1 << 20, 8, 64, 1, false, t.vram_capacity());
        t.populate(64, 0x55u);
        probe.save("ws", "a", key,
                   make_state(key, make_ids(64, 0), {64}, 1, 1, {}, true, PayloadResidency::DeviceResident), t);
        const size_t tight_budget = probe.used() + 128; // fits metadata, not demoted logits (256 B)
        probe.clear();

        SessionCache cache(tight_budget, 8, 64, 1, false, t.vram_capacity());
        cache.save("ws", "a", key,
                   make_state(key, make_ids(64, 0), {64}, 1, 1, {}, true, PayloadResidency::DeviceResident), t);
        t.populate(64, 0x66u);
        cache.save("ws", "b", key, make_state(key, make_ids(64, 200), {64}, 2, 2), t);
        assert(cache.evictions() >= 1);
        assert(cache.used() <= tight_budget);
        cache.clear();
        assert(cache.used() == 0 && cache.vram_used() == 0);
    }

    // 4. L2-only shared-block edge budget never dereferences entries.end() or exceeds budget.
    {
        FakeKvTierAdapter t;
        t.populate(128, 0x77u);
        SessionCache probe(1 << 20, 4, 64, 1);
        probe.save("ws", "s1", key, make_state(key, make_ids(64, 0), {64}, 1, 1), t);
        const size_t one_cp = probe.used();
        SessionCache cache(one_cp + 64, 4, 64, 1);
        cache.save("ws", "s1", key, make_state(key, make_ids(64, 0), {64}, 1, 1), t);
        cache.save("ws", "s2", key, make_state(key, make_ids(128, 0), {64, 64}, 2, 2), t);
        assert(cache.used() <= one_cp + 64);
        cache.clear();
        assert(cache.used() == 0);
    }
}

void test_per_session_checkpoint_cap_prevents_l1_thrash() {
    const PrefixKey key{"model", "tok", "q4", "grouped", std::nullopt};
    FakeKvTierAdapter t(32768);
    t.assistant_attached = true;
    t.logits_byte_count = 256;
    SessionCache cache(1 << 20, 4, 64, 1, false, t.vram_capacity());
    for (int turn = 0; turn < 20; ++turn) {
        int len = 64 + turn * 16;
        std::vector<int> ids = make_ids(len);
        std::vector<int> schedule{64};
        for (int k = 0; k < turn; ++k)
            schedule.push_back(16);
        assert(std::accumulate(schedule.begin(), schedule.end(), 0) == len);
        t.populate(len, 0x100u);
        t.assistant_ring.assign(t.assistant_bytes(len), static_cast<uint8_t>(0x20 + turn));
        SessionCache::State st = make_state(key, ids, schedule, 1, 1, {}, true,
                                            PayloadResidency::DeviceResident);
        st.assistant_ctx_len = len;
        st.assistant_revision = "rev-a";
        st.assistant_residency = PayloadResidency::DeviceResident;
        cache.save("ws", "s1", key, std::move(st), t);
    }
    assert(cache.demotions() == 0 && cache.evictions() == 0);
    assert(cache.vram_used() <= t.vram_capacity());
    for (int turn : {16, 17, 18, 19}) {
        int len = 64 + turn * 16;
        assert(cache.restore("ws", key, make_ids(len), t, "s1").has_value());
    }
    assert(cache.vram_hits() == 4);
    assert(cache.matched("ws", key, make_ids(64)) == 0);
    cache.clear();
    assert(cache.vram_used() == 0 && cache.used() == 0);
}

} // namespace

int main() {
    test_slab_allocator_and_pinned_pool_lifetime();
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
    test_pinned_l2_promotion_and_deferred_sync();
    test_vram_pool_demote_promote_and_clear();
    test_regressions_slab_overlap_demote_and_l2_edge();
    test_per_session_checkpoint_cap_prevents_l1_thrash();
    return 0;
}

#include "session_coordinator.hpp"
#include <cassert>
#include <cstring>
#include <sstream>

using namespace muse;

namespace {

struct FakeKvTier {
    std::vector<uint8_t> global_kv;
    std::vector<uint8_t> local_kv;
    std::vector<uint8_t> vram_pool;
    std::shared_ptr<SlabAllocator> alloc;
    std::shared_ptr<PinnedHostPool> l2_pool;
    size_t sync_calls = 0;

    explicit FakeKvTier(size_t vram_bytes = 0, size_t pinned_l2_bytes = 0, int cap = 4096)
        : global_kv(size_t(cap) * 4u, 0), local_kv(size_t(cap) * 8u, 0) {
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

    size_t bytes(bool local, int count) const { return size_t(count) * (local ? 8u : 4u); }
    void copy(bool local, int start, int count, void *host, bool restore) {
        BlockTransferOp op{local, start, count, host};
        copy_blocks(std::span<const BlockTransferOp>(&op, 1), restore);
    }
    void copy_blocks(std::span<const BlockTransferOp> ops, bool restore) {
        for (const auto &op : ops) {
            size_t stride = op.local ? 8u : 4u;
            auto &buf = op.local ? local_kv : global_kv;
            size_t off = size_t(op.start) * stride;
            size_t len = size_t(op.count) * stride;
            if (restore)
                std::memcpy(buf.data() + off, op.host, len);
            else
                std::memcpy(op.host, buf.data() + off, len);
        }
    }
    size_t vram_capacity() const { return alloc ? alloc->capacity() : 0; }
    std::shared_ptr<SlabAllocator> vram_allocator() const { return alloc; }
    void copy_device_blocks(std::span<const DeviceBlockOp> ops, bool restore, bool do_sync = true) {
        for (const auto &op : ops) {
            size_t stride = op.local ? 8u : 4u;
            auto &buf = op.local ? local_kv : global_kv;
            size_t off = size_t(op.start) * stride;
            size_t len = size_t(op.count) * stride;
            if (restore)
                std::memcpy(buf.data() + off, vram_pool.data() + op.slab.offset, len);
            else
                std::memcpy(vram_pool.data() + op.slab.offset, buf.data() + off, len);
        }
        if (do_sync)
            sync();
    }
    void demote_vram_to_host(Slab slab, void *host, size_t n) {
        std::memcpy(host, vram_pool.data() + slab.offset, n);
    }
    std::shared_ptr<PinnedHostPool> pinned_l2_pool() { return l2_pool; }
    size_t logits_bytes() const { return 0; }
    void copy_logits_device(Slab, bool, bool = false) {}
    void demote_logits_to_host(Slab, void *) {}
    void copy_logits_to_host(float *) {}
    bool has_assistant() const { return false; }
    size_t assistant_bytes(int) const { return 0; }
    void copy_assistant(int, void *, bool) {}
    void copy_assistant_device(int, Slab, bool, bool = true) {}
    void sync() { ++sync_calls; }
};
static_assert(KvTierPort<FakeKvTier>);

struct FakeServeEngine {
    Plan plan;
    PrefixState prefix;
    PrefixKey key{"rev", "tok", "q4", "grouped", std::nullopt};
    StartupTiming st{};
    int resets = 0;
    int sampler_resets = 0;
    int rewinds = 0;
    uint64_t cursor = 123;
    int snapshots = 0;
    int restores = 0;
    int turns = 0;
    std::string traced_request;
    bool image_active = false;
    int image_turns = 0;
    void prepare_vision(std::span<const int>, const std::vector<uint8_t> &rgb) {
        assert(!image_active && prefix.position() == 0);
        assert(rgb.size() == 448 * 448 * 3 + 4 && rgb[4] == image_turns);
        ++image_turns;
        image_active = true;
    }
    void clear_vision() { image_active = false; }
    bool allow_rewind = false;

    explicit FakeServeEngine(int cap = 4096, int chunk = 64) : plan(cap, chunk), prefix(plan) {}

    PrefixKey prefix_key() const { return key; }
    int prefix_position() const { return prefix.position(); }
    const PrefixState &active_prefix() const { return prefix; }
    bool assistant = false;
    bool has_drafter() const { return assistant; }
    bool drafter_aligned() const { return false; }
    void sync_stream() {}
    void reset_all() {
        prefix.reset();
        ++resets;
    }
    void reset_drafter() {}
    void reset_sampler() { ++sampler_resets; }
    bool rewind_target_tail(std::span<const int> ids) {
        if (!allow_rewind || prefix.ids().empty())
            return false;
        size_t keep = std::min(prefix.ids().size(), ids.size());
        if (keep < 2)
            return false;
        ++rewinds;
        return true;
    }
    SessionCache::State snapshot_for_cache(FakeKvTier &t) {
        ++snapshots;
        const bool l1 = t.vram_capacity() > 0;
        std::vector<float> logits = l1 ? std::vector<float>{} : std::vector<float>{1.0f, 2.0f};
        return SessionCache::State{
            prefix,
            std::move(logits),
            cursor,
            456,
            true,
            0,
            {},
            {},
            prefix.has_logits() ? (l1 ? PayloadResidency::DeviceResident : PayloadResidency::Host)
                                : PayloadResidency::None,
            PayloadResidency::None};
    }
    void restore_from_cache(const SessionCache::State &state, FakeKvTier &) {
        cursor = state.rng;
        ++restores;
        prefix.restore(state.prefix);
    }
    std::vector<int> generate_speculative_turn(std::span<const int> ids, int limit, int,
                                               const SamplerConfig &sampler, const SpeculationOptions &opts,
                                               DFlashStats *stats, RunStats *run,
                                               std::function<void(bool)> checkpoint,
                                               std::function<bool(int)> emit) {
        assert(assistant && opts.sampling == DraftSampling::Probabilistic);
        stats->sampling_mode = "probabilistic";
        return generate_turn(ids, limit, sampler, run, checkpoint, emit);
    }
    std::vector<int> generate_turn(std::span<const int> ids, int limit, const SamplerConfig &sampler,
                                   RunStats *run_st, std::function<void(bool)> ckpt,
                                   std::function<bool(int)> emit) {
        ++turns;
        if (InferenceTrace::current)
            traced_request = InferenceTrace::current->request_id;
        int reused = prefix.prepare(key, ids, limit);
        auto suffix = ids.subspan(size_t(reused));
        for (size_t off = 0; off < suffix.size(); off += size_t(plan.chunk)) {
            auto sub = suffix.subspan(off, std::min(size_t(plan.chunk), suffix.size() - off));
            prefix.forward(sub, [](int, auto) { return true; });
            if (ckpt)
                ckpt(off + sub.size() == suffix.size());
        }
        std::vector<int> out;
        for (int i = 0; i < limit; ++i) {
            if (!sampler.greedy()) ++cursor;
            int tok = 100 + i;
            out.push_back(tok);
            if (emit && !emit(tok))
                break;
        }
        if (run_st) {
            run_st->prompt_tokens = int(ids.size());
            run_st->prefill_tokens_run = int(suffix.size());
            run_st->generated_tokens = int(out.size());
        }
        return out;
    }
    const StartupTiming &startup_timing() const { return st; }
};
static_assert(ServeEnginePort<FakeServeEngine, FakeKvTier>);

void test_dflash_fallback_and_timing() {
    const SamplerConfig sampled{1.f, 64, .95f, 906};
    using enum DraftSampling;
    using namespace std::string_view_literals;
    assert(dflash_fallback(sampled, Off, true, 8, 16) == "chunk"sv);
    assert(dflash_fallback(sampled, Off, true, 16, 16) == "off"sv);
    assert(dflash_fallback(sampled, Auto, false, 16, 16) == "no_assistant"sv);
    assert(dflash_fallback(sampled, Auto, true, 16, 16, true) == "vision"sv);
    assert(dflash_fallback(sampled, Auto, true, 16, 16, false, false) == "unaligned"sv);
    assert(dflash_fallback(sampled, Auto, true, 16, 16) == ""sv);
    assert(dflash_fallback({1.f, 1}, Off, true, 16, 16) == ""sv);
    assert(dflash_fallback({}, Off, true, 8, 16) == "chunk"sv);
    DFlashStats stats{};
    assert(speculation_json(stats).find(R"("verify_ms":null)") != std::string::npos);
    stats.timed = true;
    stats.generated_tokens = 128;
    stats.verified_emitted = 30;
    stats.cycles = 16;
    assert(speculation_json(stats).find(R"("verified_emitted":30,"standalone_tokens":97,"tokens_per_cycle":1.875)") != std::string::npos);
    stats.target_verify_ms = 3.25;
    assert(speculation_json(stats).find(R"("verify_ms":3.25)") != std::string::npos);
}

void test_sampling_dispatch() {
    FakeKvTier transfer;
    FakeServeEngine engine;
    engine.assistant = true;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.default_sampler = {1, 64, .95f, 906};
    cfg.speculation.sampling = parse_draft_sampling("probabilistic");
    SessionCoordinator coord(engine, transfer, SessionCache(0, 4, 64, 64, false, 0), cfg);
    std::ostringstream out, err;
    std::istringstream acks("next\nstop\n");
    coord.handle_line(R"({"ids":[1],"request_id":"abc","stream":true,"token_ack":true,"max_tokens":10})",
                      out, err, {}, &acks);
    assert(out.str().find(R"("spec_sampling_mode":"probabilistic")") != std::string::npos);
    assert(out.str().find(R"("out_ids":[100,101])") != std::string::npos);
    out.str("");
    coord.handle_line(R"({"ids":[1,2],"max_tokens":1})", out, err);
    assert(out.str().find(R"("spec_fallback_reason":"unaligned")") != std::string::npos);
    for (int k : {0, 65}) {
        out.str("");
        coord.handle_line(R"({"ids":[1,2],"max_tokens":1,"top_k":)" + std::to_string(k) + "}", out, err);
        assert(out.str().find(R"("spec_fallback_reason":"top_k")") != std::string::npos);
    }
}

void test_jsonl_codec_and_cadence() {
    SamplerConfig def{0.0f, 0, 1.0f, 906};
    // '.' is intentionally permitted in --serve identifiers.
    auto req = parse_serve_request(
        R"({"workspace_id":"ws.1","session_id":"sess.a_2","request_id":"req-3.0","ids":[1,2,3],"max_tokens":4,"temp":0.5,"seed":77,"stream":true})",
        16, def);
    assert(req.workspace_id == "ws.1" && req.session_id == "sess.a_2" &&
           req.request_id == "req-3.0");
    assert(req.ids == (std::vector<int>{1, 2, 3}) && req.max_tokens == 4 && req.seeded &&
           req.sampler.seed == 77 && req.stream);

    auto reject = [&](const std::string &line) {
        bool threw = false;
        try {
            (void)parse_serve_request(line, 16, def);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw);
    };
    reject(R"({"workspace_id":"bad/id","ids":[1]})");
    reject(R"({"ids":[1],"rgb":"ff"})");
    reject(R"({"ids":[1],"rgb_frames":"01000100"})");
    reject(R"({"ids":[1],"rgb_frames":"00000100"})");
    reject(R"({"ids":[1],"rgb_frames":"ffffffff"})");
    std::string mixed = "02000100" + std::string(2*2*vision::token_bytes,'0') +
                        "01000300" + std::string(2*3*vision::token_bytes,'f');
    auto decoded = parse_serve_request(R"({"ids":[1],"rgb_frames":")" + mixed + R"("})",16,def);
    auto frames = vision::frames(decoded.rgb);
    assert(frames.size()==2 && frames[0].cols==2 && frames[1].rows==3);
    assert(frames[0].data[0]==0 && frames[1].data[0]==255);
    reject(R"({"ids":[1],"temp":nan})");
    reject(R"({"ids":[1],"top_p":inf})");

    // CheckpointCadence single source of truth.
    CheckpointCadence cad{512, true};
    assert(should_save_checkpoint(512, 64, 1024, 64, false, cad));
    assert(!should_save_checkpoint(448, 64, 1024, 64, false, cad));
    assert(should_save_checkpoint(960, 64, 1024, 64, false, cad)); // tail_checkpoint
    assert(should_save_checkpoint(100, 64, 100, 64, true, cad));   // is_last
    assert(expired_assistant_prefix(2560, 512, 2048, true, 0, {0, false}) == 512);
    assert(expired_assistant_prefix(2560, 512, 2048, true, 0, {2048, false}) == 0);
}

void test_coordinator_lifecycle_cache_and_cancel() {
    FakeKvTier transfer(16384, 16384);
    FakeServeEngine engine;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.default_max_tokens = 3;
    cfg.cache_enabled = true;
    cfg.min_tokens = 64;
    cfg.cadence = CheckpointCadence{128, false};

    SessionCoordinator coord(engine, transfer,
                             SessionCache(1 << 20, 4, 64, 64, false, transfer.vram_capacity()),
                             cfg);
    std::ostringstream out, err;

    // 1. Blank line ignored.
    assert(!coord.handle_line("   \t  ", out, err));

    // 2. First turn saves checkpoint on session s1.
    std::string p1 = R"({"workspace_id":"ws.1","session_id":"s.1","request_id":"r.1","ids":[)";
    for (int i = 0; i < 128; ++i)
        p1 += (i ? "," : "") + std::to_string(i + 1);
    p1 += R"(],"max_tokens":2,"stream":true})";
    auto traced = p1.substr(0, p1.size() - 1) + R"(,"trace_layers":true})";
    assert(coord.handle_line(traced, out, err));
    assert(engine.traced_request == "r.1" && !InferenceTrace::current);
    engine.traced_request.clear();
    assert(engine.snapshots == 1 && coord.saved_position() == 128);
    assert(out.str().find("\"request_id\":\"r.1\",\"token\":100") != std::string::npos);

    // Identical placeholder sequences with distinct pixels must bypass all KV hits.
    for (char c : {'0', '1'}) {
        std::string image = p1.substr(0, p1.size() - 1) + R"(,"rgb":"0)" + c +
                            std::string(448 * 448 * 6 - 2, '0') + R"("})";
        assert(coord.handle_line(image, out, err));
        assert(engine.traced_request.empty());
        assert(engine.prefix_position() == 0 && !engine.image_active);
        assert(engine.snapshots == 1 && engine.restores == 0);
    }
    assert(engine.image_turns == 2 && coord.saved_position() == 0);

    // 3. Switch to s2 -> saves/resets; switch back to s1 -> restores from L1 cache!
    out.str("");
    std::string p2 = R"({"workspace_id":"ws.1","session_id":"s.2","request_id":"r.2","ids":[)";
    for (int i = 0; i < 64; ++i)
        p2 += (i ? "," : "") + std::to_string(500 + i);
    p2 += R"(],"max_tokens":2})";
    assert(coord.handle_line(p2, out, err));
    assert(coord.active_session() == "s.2");

    out.str("");
    assert(coord.handle_line(p1, out, err));
    assert(engine.restores == 1 && coord.cache().vram_hits() == 1);

    // 4. clear_cache resets active session and clears cache bytes.
    out.str("");
    assert(coord.handle_line(R"({"clear_cache":"all"})", out, err));
    assert(out.str().find("\"ok\":true,\"cache_bytes\":0") != std::string::npos);
    assert(coord.saved_position() == 0);

    // 5. Cancellation during emit/checkpoint resets state cleanly and emits error JSON.
    out.str("");
    err.str("");
    assert(coord.handle_line(p1, out, err, [] { return true; }));
    assert(out.str().find("\"error\":\"cancelled\"") != std::string::npos);
    assert(coord.saved_position() == 0);
}

void test_coordinator_rewind_without_cache() {
    FakeKvTier transfer;
    FakeServeEngine engine;
    engine.allow_rewind = true;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.default_max_tokens = 2;
    cfg.cache_enabled = false;
    SessionCoordinator coord(engine, transfer, SessionCache(0, 1, 64, 64), cfg);
    std::ostringstream out, err;
    assert(coord.handle_line(R"({"workspace_id":"w","session_id":"s","ids":[1,2,3,4]})", out, err));
    assert(coord.handle_line(R"({"workspace_id":"w","session_id":"s","ids":[1,2,9,9]})", out, err));
    assert(engine.rewinds == 1);
}

void test_coordinator_validation_preserves_kv_and_strict_json() {
    // Strict JSONL parsing checks
    auto ids_ws = parse_ids(" 1, 2 , 3 ");
    assert((ids_ws == std::vector<int>{1, 2, 3}));
    auto expect_bad = [](const std::string &line) {
        bool threw = false;
        try {
            (void)parse_serve_request(line, 16, SamplerConfig{});
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        assert(threw);
    };
    expect_bad(R"({"ids":[1,2],"max_tokens":10abc})");
    expect_bad(R"({"ids":[1,2],"seed":-1})");
    expect_bad(R"({"ids":[1,2],"temp":0.5xyz})");

    // Invalid max_tokens or sampler must NOT reset active KV.
    FakeKvTier transfer;
    FakeServeEngine engine;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.default_max_tokens = 2;
    cfg.cache_enabled = false;
    SessionCoordinator coord(engine, transfer, SessionCache(0, 1, 64, 64), cfg);
    std::ostringstream out, err;
    assert(coord.handle_line(R"({"workspace_id":"w","session_id":"s","ids":[1,2,3,4]})", out, err));
    const int pos_after = engine.prefix_position();
    assert(pos_after >= 4);
    out.str("");
    assert(coord.handle_line(R"({"workspace_id":"w","session_id":"s","ids":[1,2,3,4],"max_tokens":0})", out, err));
    assert(out.str().find("\"error\"") != std::string::npos);
    assert(engine.prefix_position() == pos_after);
    out.str("");
    assert(coord.handle_line(R"({"workspace_id":"w","session_id":"s","ids":[1,2,3,4],"temp":-1})", out, err));
    assert(out.str().find("\"error\"") != std::string::npos);
    assert(engine.prefix_position() == pos_after);
}

void test_single_draw_restore() {
    FakeKvTier transfer(16384, 16384);
    FakeServeEngine engine;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.cache_enabled = true;
    cfg.min_tokens = 1;
    SessionCoordinator coord(engine, transfer, SessionCache(1 << 20, 4, 64, 1), cfg);
    std::ostringstream out, err;
    const auto a = R"({"ids":[1,2],"session_id":"a","max_tokens":1,"temp":1})";
    assert(coord.handle_line(a, out, err));
    assert(engine.cursor == 124);
    assert(coord.handle_line(R"({"ids":[3],"session_id":"b","max_tokens":1})", out, err));
    assert(coord.handle_line(a, out, err));
    assert(engine.restores == 1 && engine.cursor == 125);
}

void test_pre_cancelled_emit_and_map_overload() {
    // (a) With is_cancelled() already true, a streaming token_ack request
    // must not emit '"ack":true' or invoke ack_reader at all.
    FakeKvTier transfer;
    FakeServeEngine engine;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096;
    cfg.chunk = 64;
    cfg.default_max_tokens = 4;
    cfg.cache_enabled = false;
    SessionCoordinator coord(engine, transfer, SessionCache(0, 1, 64, 64), cfg);
    std::ostringstream out, err;
    bool ack_invoked = false;
    std::function<bool(std::string &)> ack_reader = [&](std::string &) {
        ack_invoked = true;
        return true;
    };
    assert(coord.handle_line(R"({"ids":[1,2],"stream":true,"token_ack":true,"max_tokens":4})",
                             out, err, [] { return true; }, nullptr, ack_reader));
    assert(!ack_invoked);
    assert(out.str().find(R"("ack":true)") == std::string::npos);
    assert(out.str().find(R"("token":100)") == std::string::npos);
    assert(out.str().find(R"("error":"cancelled")") != std::string::npos);
    // Non-ack streaming request must likewise emit no token JSON.
    out.str("");
    assert(coord.handle_line(R"({"ids":[1,2],"stream":true,"max_tokens":2})", out, err,
                             [] { return true; }));
    assert(out.str().find(R"("token":)") == std::string::npos);

    // (b) The fields-map overload matches the string overload.
    SamplerConfig def{0.0f, 0, 1.0f, 906};
    const std::string line =
        R"({"workspace_id":"ws.1","session_id":"sess.a_2","request_id":"req-3.0","ids":[1,2,3],"max_tokens":4,"temp":0.5,"seed":77,"stream":true})";
    auto from_line = parse_serve_request(line, 16, def);
    auto from_map = parse_serve_request(parse_flat_json(line), 16, def);
    assert(from_map.workspace_id == from_line.workspace_id &&
           from_map.session_id == from_line.session_id &&
           from_map.request_id == from_line.request_id &&
           from_map.ids == from_line.ids && from_map.max_tokens == from_line.max_tokens &&
           from_map.seeded == from_line.seeded && from_map.sampler.seed == from_line.sampler.seed &&
           from_map.sampler.temperature == from_line.sampler.temperature &&
           from_map.sampler.top_k == from_line.sampler.top_k &&
           from_map.sampler.top_p == from_line.sampler.top_p && from_map.stream == from_line.stream &&
           from_map.trace_layers == from_line.trace_layers &&
           from_map.token_ack == from_line.token_ack && from_map.reset == from_line.reset);
    // Map overload rejects bad fields just like the string overload.
    bool threw = false;
    try {
        (void)parse_serve_request(parse_flat_json(R"({"workspace_id":"bad/id","ids":[1]})"), 16, def);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
    // A valid request_id in the map is preserved in error JSON while a bad
    // later field fails.
    FakeKvTier transfer2;
    FakeServeEngine engine2;
    ServeCoordinatorConfig cfg2;
    cfg2.capacity = 4096;
    cfg2.chunk = 64;
    cfg2.default_max_tokens = 2;
    cfg2.cache_enabled = false;
    SessionCoordinator coord2(engine2, transfer2, SessionCache(0, 1, 64, 64), cfg2);
    std::ostringstream out2, err2;
    assert(coord2.handle_line(R"({"request_id":"req_bad","ids":[1,,2]})", out2, err2));
    assert(out2.str().find(R"("request_id":"req_bad")") != std::string::npos);
    out2.str("");
    assert(coord2.handle_line(R"({"request_id":"bad id!","ids":[1,,2]})", out2, err2));
    assert(out2.str().find("request_id") == std::string::npos);
}

void test_strict_json_rejections_and_request_id_errors() {
    auto expect_bad = [](const std::string &line) {
        bool threw = false;
        try { (void)parse_serve_request(line, 16, SamplerConfig{}); }
        catch (const std::exception &) { threw = true; }
        assert(threw);
    };
    expect_bad(R"({"ids":[1,,2]})");
    expect_bad(R"({"ids":[1,2],"stream":1})");
    expect_bad(R"({"ids":[1,2],"reset":"true"})");
    expect_bad(R"({"ids":[1,2],"ids":[1,2]})");
    // "max_tokens" inside another string field must be ignored (valid request).
    auto ok = parse_serve_request(R"({"ids":[1,2],"clear_cache":"max_tokens", "max_tokens":5})", 16, SamplerConfig{});
    // clear_cache path returns early, so fall through check via a plain string field below.
    (void)ok;
    auto ok2 = parse_serve_request(R"({"ids":[1,2],"workspace_id":"max_tokens", "max_tokens":7})", 16, SamplerConfig{});
    assert(ok2.max_tokens == 7);
    // error includes valid request_id, omits malformed one
    FakeKvTier transfer;
    FakeServeEngine engine;
    ServeCoordinatorConfig cfg;
    cfg.capacity = 4096; cfg.chunk = 64; cfg.default_max_tokens = 2; cfg.cache_enabled = false;
    SessionCoordinator coord(engine, transfer, SessionCache(0, 1, 64, 64), cfg);
    std::ostringstream out, err;
    assert(coord.handle_line(R"({"request_id":"req_bad","ids":[1,,2]})", out, err));
    assert(out.str().find("\"error\"") != std::string::npos);
    assert(out.str().find("\"request_id\":\"req_bad\"") != std::string::npos);
    out.str("");
    assert(coord.handle_line(R"({"request_id":"bad id!","ids":[1,,2]})", out, err));
    assert(out.str().find("\"request_id\"") == std::string::npos);
}
} // namespace

int main() {
    test_dflash_fallback_and_timing();
    test_single_draw_restore();
    test_sampling_dispatch();
    test_jsonl_codec_and_cadence();
    test_coordinator_lifecycle_cache_and_cancel();
    test_coordinator_rewind_without_cache();
    test_coordinator_validation_preserves_kv_and_strict_json();
    test_pre_cancelled_emit_and_map_overload();
    test_strict_json_rejections_and_request_id_errors();
    std::cout << "session coordinator tests PASS\n";
    return 0;
}

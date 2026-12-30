#include "speculative_scheduler.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

using namespace muse;

namespace {

struct FakeSpeculativeDriver {
    int pos = 0;
    int ring = 128;
    int capacity = max_context;
    int standalone_calls = 0;
    int standalone_batches = 0;
    int flush_calls = 0;
    int verify_calls = 0;
    int gpu_matches = -1;
    int rollback_calls = 0;
    int swa_restore_calls = 0;
    int last_rollback_pos = -1;
    int last_commit_count = -1;
    int last_block = -1;
    bool last_device_ready = false;
    bool last_cost_sync = false;
    bool capacity_checked = false;

    std::vector<int> standalone_tokens;
    std::vector<int> verify_preds;
    std::vector<std::vector<int>> verify_preds_queue;
    std::vector<std::vector<int>> assistant_drafts_queue;

    int position() const { return pos; }

    void ensure_capacity_for_token(int p, int) {
        capacity_checked = true;
        if (p >= capacity)
            throw std::out_of_range("capacity exceeded");
    }

    void flush_deferred_events() { ++flush_calls; }

    int step_standalone(int, int, int idx, bool &device_ready) {
        ++standalone_calls;
        int tok = standalone_tokens.empty()
                      ? (500 + standalone_calls)
                      : standalone_tokens[std::min<size_t>(size_t(idx + standalone_calls - 1),
                                                           standalone_tokens.size() - 1)];
        pos += 1;
        device_ready = true;
        last_device_ready = device_ready;
        return tok;
    }

    void finish_standalone_batch(int count, bool sync_for_cost) {
        if (count > 0)
            ++standalone_batches;
        last_cost_sync = sync_for_cost;
    }

    VerifyResult verify_block(int verify_pos, int anchor, const SpeculativeStepPlan &step,
                      std::span<const int> drafts, std::vector<int> &verify_ids,
                      std::vector<int32_t> &preds) {
        ++verify_calls;
        const int block = step.choice.block;
        verify_ids[0] = anchor;
        if (step.choice.source != DraftSource::Lookup && !step.is_forced) {
            if (!assistant_drafts_queue.empty()) {
                auto d = assistant_drafts_queue.front();
                assistant_drafts_queue.erase(assistant_drafts_queue.begin());
                assert(int(d.size()) == block - 1);
                std::copy(d.begin(), d.end(), verify_ids.begin() + 1);
            } else {
                for (int i = 1; i < block; ++i)
                    verify_ids[size_t(i)] = 1000 + verify_calls * 100 + i;
            }
        } else {
            assert(int(drafts.size()) == block - 1);
            std::copy(drafts.begin(), drafts.end(), verify_ids.begin() + 1);
        }

        if (!verify_preds_queue.empty()) {
            auto p = verify_preds_queue.front();
            verify_preds_queue.erase(verify_preds_queue.begin());
            assert(int(p.size()) >= block);
            for (int i = 0; i < block; ++i)
                preds[size_t(i)] = p[size_t(i)];
        } else if (!verify_preds.empty()) {
            for (int i = 0; i < block; ++i)
                preds[size_t(i)] = verify_preds[size_t(i)];
        } else {
            for (int i = 0; i < block; ++i)
                preds[size_t(i)] = 9000 + i;
        }
        pos = verify_pos + block;
        return {(verify_pos + block) > ring, gpu_matches};
    }

    void rollback_and_commit(int verify_pos, int kv_commit, int cur_block, bool need_swa_backup,
                             bool sync_for_cost) {
        last_commit_count = kv_commit;
        last_block = cur_block;
        last_cost_sync = sync_for_cost;
        if (kv_commit < cur_block) {
            ++rollback_calls;
            last_rollback_pos = verify_pos + kv_commit;
            pos = last_rollback_pos;
            if (need_swa_backup)
                ++swa_restore_calls;
        }
    }
};

static_assert(SpeculativeDriverPort<FakeSpeculativeDriver>);

void test_tail_and_capacity_guards() {
    std::vector<int> prompt{1, 2, 3, 4};
    std::vector<int> out{10};

    // DFlash-only tail guards: rem_out <= 2 standalone(rem_out), <= 3 block 4, <= 7 block 8.
    {
        SpeculativeScheduler sched({.draft_block = 16,
                                    .chunk_size = 128,
                                    .capacity = 4096,
                                    .has_assistant = true,
                                    .adaptive_block = false,
                                    .lookup = false,
                                    .cost_policy = false});
        auto p2 = sched.decide(100, 2, false, prompt, 12, out);
        assert(p2.kind == SpeculativeStepKind::Standalone && p2.standalone_cap == 2);

        auto p3 = sched.decide(100, 3, false, prompt, 12, out);
        assert(p3.kind == SpeculativeStepKind::Verify && p3.choice.block == 4);

        auto p7 = sched.decide(100, 7, false, prompt, 12, out);
        assert(p7.kind == SpeculativeStepKind::Verify && p7.choice.block == 8);

        auto p8 = sched.decide(100, 8, false, prompt, 12, out);
        assert(p8.kind == SpeculativeStepKind::Verify && p8.choice.block == 16);
    }

    // DFlash-only capacity guard: non-adaptive falls back to standalone when cap_rem < max_block.
    {
        SpeculativeScheduler sched({.draft_block = 16,
                                    .chunk_size = 128,
                                    .capacity = 110,
                                    .has_assistant = true,
                                    .adaptive_block = false,
                                    .lookup = false,
                                    .cost_policy = false});
        auto p = sched.decide(100, 20, false, prompt, 40, out);
        assert(p.kind == SpeculativeStepKind::Standalone && p.standalone_cap == 1);
    }

    // Adaptive DFlash-only capacity guard steps down 16 -> 8 -> 4 -> 1.
    {
        SpeculativeScheduler sched({.draft_block = 16,
                                    .chunk_size = 128,
                                    .capacity = 110,
                                    .has_assistant = true,
                                    .adaptive_block = true,
                                    .lookup = false,
                                    .cost_policy = false});
        auto p8 = sched.decide(100, 20, false, prompt, 40, out);
        assert(p8.kind == SpeculativeStepKind::Verify && p8.choice.block == 8);

        auto p4 = sched.decide(104, 20, false, prompt, 40, out);
        assert(p4.kind == SpeculativeStepKind::Verify && p4.choice.block == 4);

        auto p1 = sched.decide(107, 20, false, prompt, 40, out);
        assert(p1.kind == SpeculativeStepKind::Standalone);
    }

    // Lookup/cost halving guard: max_block halves until <= cap_rem and <= rem_out + 1.
    {
        SpeculativeScheduler sched({.draft_block = 16,
                                    .chunk_size = 128,
                                    .capacity = 109,
                                    .has_assistant = true,
                                    .adaptive_block = false,
                                    .lookup = true,
                                    .cost_policy = false});
        auto p = sched.decide(100, 20, false, prompt, 40, out);
        assert(p.kind == SpeculativeStepKind::Verify && p.choice.block == 8);

        auto p_tail = sched.decide(10, 5, false, prompt, 40, out);
        assert(p_tail.kind == SpeculativeStepKind::Verify && p_tail.choice.block == 4);
    }
}

void test_verify_rollback_and_swa_restore() {
    FakeSpeculativeDriver driver;
    driver.pos = 126;
    driver.ring = 128; // verify_pos + 4 = 130 > 128 -> SWA backup/restore required
    std::vector<int> prompt{1, 2, 3};
    std::vector<int> out{10};

    // Match 2 of 3 drafts -> emit 3 tokens (preds[0], preds[1], preds[2]), rollback 1 slot.
    std::vector<std::vector<int>> forced{{20, 21, 22}};
    driver.verify_preds_queue.push_back({20, 21, 99, 100});

    SpeculativeScheduler sched({.draft_block = 4,
                                .chunk_size = 128,
                                .capacity = 512,
                                .has_assistant = true});
    auto summary = run_speculative_loop(driver, sched, prompt, 10, 4, 2, 3, &forced, out, {});
    assert(summary.cycles == 1);
    assert(summary.total_proposed == 3);
    assert(summary.total_accepted == 2);
    assert(out.size() == 4 && out[1] == 20 && out[2] == 21 && out[3] == 99);
    assert(driver.rollback_calls == 1);
    assert(driver.swa_restore_calls == 1);
    assert(driver.last_rollback_pos == 129);
    assert(driver.pos == 129);
}

void test_eos_and_emit_cancellation_rollback() {
    // Mid-block EOS rolls back remaining draft slots.
    {
        FakeSpeculativeDriver driver;
        driver.pos = 10;
        driver.ring = 128;
        std::vector<int> prompt{1, 2, 3};
        std::vector<int> out{10};
        std::vector<std::vector<int>> forced{{20, 2, 22}}; // token 2 is EOS
        driver.verify_preds_queue.push_back({20, 2, 22, 23});

        SpeculativeScheduler sched({.draft_block = 4,
                                    .chunk_size = 128,
                                    .capacity = 512,
                                    .has_assistant = true});
        auto summary = run_speculative_loop(driver, sched, prompt, 10, 10, 2, 3, &forced, out, {});
        assert(summary.cycles == 1);
        assert(out == (std::vector<int>{10, 20, 2}));
        assert(driver.pos == 12);
        assert(driver.rollback_calls == 1);
        assert(summary.total_accepted == 2);
    }

    // Mid-block emit cancellation stops immediately and rolls back un-emitted draft slots.
    {
        FakeSpeculativeDriver driver;
        driver.pos = 10;
        driver.ring = 128;
        std::vector<int> prompt{1, 2, 3};
        std::vector<int> out{10};
        std::vector<std::vector<int>> forced{{20, 21, 22}};
        driver.verify_preds_queue.push_back({20, 21, 22, 23});
        int seen = 0;
        auto emit = [&](int) { return ++seen < 2; }; // cancel on 2nd emitted token

        SpeculativeScheduler sched({.draft_block = 4,
                                    .chunk_size = 128,
                                    .capacity = 512,
                                    .has_assistant = true});
        auto summary =
            run_speculative_loop(driver, sched, prompt, 10, 10, 2, 3, &forced, out, emit);
        assert(summary.cycles == 1);
        assert(out == (std::vector<int>{10, 20, 21}));
        assert(driver.pos == 12);
        assert(driver.rollback_calls == 1);
        assert(summary.total_accepted == 2);
    }
}

void test_adaptive_lifecycle_and_bypass() {
    FakeSpeculativeDriver driver;
    driver.pos = 0;
    driver.ring = 4096;
    std::vector<int> prompt{1, 2, 3};
    std::vector<int> out{10};

    // Push zero-match predictions to force 16 -> 8 -> 4 -> bypass (8 standalone steps) -> 4 -> tail.
    for (int i = 0; i < 7; ++i)
        driver.verify_preds_queue.push_back(std::vector<int>(16, 999));

    SpeculativeScheduler sched({.draft_block = 16,
                                .chunk_size = 128,
                                .capacity = 4096,
                                .has_assistant = true,
                                .adaptive_block = true,
                                .lookup = false,
                                .cost_policy = false});
    // 1 init + 6 verify (2@16, 2@8, 2@4) + 8 bypass + 1 verify@4 + 2 tail standalone = 18.
    auto summary = run_speculative_loop(driver, sched, prompt, 10, 18, 2, 3, nullptr, out, {});
    assert(summary.cycles == 7);
    assert(sched.total_bypass_steps() == AdaptiveDraftPolicy::kBypassSteps);
    assert(sched.policy().transitions == 4);
    assert(sched.policy().current_block() == 4);
    assert(sched.block_cycles() == (std::array<int, 3>{3, 2, 2}));
    assert(driver.standalone_calls == AdaptiveDraftPolicy::kBypassSteps + 2);
    assert(out.size() == 18);
}

void test_prompt_lookup_and_halving() {
    FakeSpeculativeDriver driver;
    driver.pos = 50;
    driver.ring = 4096;

    // Repeating prefix yields a 4-token match after anchor is appended -> lookup draft of 3..15 tokens.
    std::vector<int> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3};
    std::vector<int> out{4}; // anchor appended after prompt on lookup init

    // Make lookup propose [5, 6, 7] (block=4) and target verify match all 3.
    driver.verify_preds_queue.push_back({5, 6, 7, 8});

    SpeculativeScheduler sched({.draft_block = 16,
                                .chunk_size = 128,
                                .capacity = 4096,
                                .has_assistant = false,
                                .adaptive_block = false,
                                .lookup = true,
                                .cost_policy = false});
    // Verify 1 cycle matching 3 drafts -> 4 emitted tokens (5,6,7,8), total out size 5.
    auto summary = run_speculative_loop(driver, sched, prompt, 4, 5, 2, 3, nullptr, out, {});
    assert(summary.cycles == 1);
    assert(sched.lookup_hits() == 1);
    assert(sched.lookup_accepted() == 3);
    assert(sched.block_cycles()[0] == 1); // halved from 16 to 4 based on 3 available draft tokens
    assert(out == (std::vector<int>{4, 5, 6, 7, 8}));
}

void test_cost_policy_and_cross_bin_reset() {
    FakeSpeculativeDriver driver;
    driver.pos = 100;
    driver.ring = 4096;
    std::vector<int> prompt{1, 2, 3, 4};
    std::vector<int> out{10};

    SpeculativeScheduler sched({.draft_block = 4,
                                .chunk_size = 128,
                                .capacity = 65536,
                                .has_assistant = true,
                                .adaptive_block = false,
                                .lookup = false,
                                .cost_policy = true});
    // Step 1: target calibration (no cost recorded yet -> standalone).
    auto p0 = sched.decide(100, 20, false, prompt, 30, out);
    assert(p0.kind == SpeculativeStepKind::Standalone);
    sched.observe_standalone(100, 20.0);
    assert(sched.calibration_cycles() == 1);

    // Step 2: assistant arm calibration (block=4).
    auto p1 = sched.decide(101, 20, false, prompt, 30, out);
    assert(p1.kind == SpeculativeStepKind::Verify && p1.choice.source == DraftSource::Assistant);
    sched.observe_verify(101, p1, 0, 1, 25.0); // slower than target (1st slow)
    assert(sched.calibration_cycles() == 2);

    // Step 3: 2nd slow assistant sample triggers 16-step bypass in bin 0 (< 32768).
    sched.observe_verify(102, p1, 0, 1, 25.0);
    auto p_byp = sched.decide(103, 20, false, prompt, 30, out);
    assert(p_byp.kind == SpeculativeStepKind::Standalone && p_byp.cost_bypass);
    assert(sched.total_bypass_steps() == 1);

    // Cross-bin boundary at pos = 32768 resets bypass state and needs target calibration again.
    auto p_bin1 = sched.decide(32768, 20, false, prompt, 30, out);
    assert(p_bin1.kind == SpeculativeStepKind::Standalone && !p_bin1.cost_bypass);
}

void test_auto_calibration_isolation() {
    AutoCalibration cache;
    SamplerConfig a{1.f, 64, .95f, 906}, b{1.f, 32, .95f, 906};
    auto *costs = cache.for_request(a, false, false);
    assert(costs);
    costs->observe(2048, {}, 10);
    costs->observe(2048, {DraftSource::Assistant, 4}, 12);
    costs->observe(2048, {DraftSource::Probabilistic, 4}, 12);
    assert(costs->bypassing(2048));
    assert(!cache.for_request(b, true, false));
    assert(!cache.for_request(b, false, true));
    assert(cache.for_request(a, false, false)->bypassing(2048));
    ++a.seed;
    assert(cache.for_request(a, false, false)->bypassing(2048));
    assert(!cache.for_request(b, false, false)->bypassing(2048));
}

void test_sampled_blocks() {
    DraftCosts costs;
    costs.observe(2048, {}, 10);
    auto choose = [&](int remaining) {
        return costs.choose(2048, 0, true, 16, DraftSampling::Auto, remaining);
    };
    for (int block : {4, 8, 16}) {
        for (int i = 0; i < 4; ++i) {
            auto c = choose(256);
            assert((c == DraftChoice{DraftSource::Probabilistic, block}));
            costs.observe(2048, c, 20, block, true);
        }
    }
    assert(choose(17).block == 4);
    assert(choose(64).block == 8);
    assert(choose(256).block == 16);
    assert(costs.choose(65536, 0, true, 16, DraftSampling::Auto).block == 1);
    DraftCosts variable;
    variable.observe(0, {}, 10);
    for (int n : {1, 1, 4, 4})
        variable.observe(0, {DraftSource::Probabilistic, 4}, 20, n, true);
    // 80 ms for 10 tokens beats 10 ms/token despite two early misses.
    assert((variable.choose(0, 0, true, 16, DraftSampling::Auto) ==
            DraftChoice{DraftSource::Probabilistic, 4}));
    DraftCosts slow;
    slow.observe(0, {}, 10);
    for (int i = 0; i < 7; ++i) {
        auto c = slow.choose(0, 0, true, 16, DraftSampling::Auto);
        assert(c.block == 4);
        slow.observe(0, c, 20, 1, true);
    }
    for (int i = 0; i < 16; ++i) {
        assert(slow.choose(0, 0, true, 16, DraftSampling::Auto).block == 1);
        slow.observe(0, {}, 10, 1, true);
    }
    assert(slow.choose(0, 0, true, 16, DraftSampling::Auto).block == 4);
    for (int block : {4, 8, 16}) {
        for (int matches = 0; matches < block; ++matches) {
            FakeSpeculativeDriver driver;
            driver.pos = 2047;
            driver.ring = 2048;
            driver.gpu_matches = matches;
            SpeculativeScheduler scheduler({.draft_block = block, .capacity = 262144,
                .has_assistant = true, .sampling = DraftSampling::Probabilistic});
            std::vector<int> out{10};
            auto summary = run_speculative_loop(driver, scheduler, {}, 10, 20, 2, 3, nullptr,
                out, [&](int) { return int(out.size()) < matches + 2; });
            assert(summary.cycles == 1 && summary.probabilistic_cycles == 1);
            assert(summary.matched_emitted == matches && summary.rejected == (matches < block - 1));
            assert(driver.pos == 2048 + matches && driver.last_commit_count == matches + 1);
            assert(driver.swa_restore_calls == (matches < block - 1));
        }
    }
}

void test_forced_cycle_mismatch_throws() {
    FakeSpeculativeDriver driver;
    driver.pos = 10;
    driver.ring = 128;
    std::vector<int> prompt{1, 2, 3};
    std::vector<int> out{10};
    std::vector<std::vector<int>> bad_forced{{20, 21}}; // expected 3 drafts for block=4

    SpeculativeScheduler sched({.draft_block = 4,
                                .chunk_size = 128,
                                .capacity = 512,
                                .has_assistant = true});
    bool threw = false;
    try {
        (void)run_speculative_loop(driver, sched, prompt, 10, 8, 2, 3, &bad_forced, out, {});
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
}

} // namespace

int main() {
    {
        std::atomic<int> active{3};
        muse::SpeculativeSchedulerConfig cfg{.draft_block = 16, .has_assistant = true,
            .adaptive_block = true, .decoders = &active};
        muse::SpeculativeScheduler scheduler(cfg);
        for (int count : {3, 2, 1}) {
            active = count;
            auto step = scheduler.decide(10, 64, false, {}, 64, {});
            assert(step.choice.block == (count == 3 ? 4 : count == 2 ? 8 : 16));
        }
        active = 3;
        cfg.adaptive_block = false;
        muse::SpeculativeScheduler fixed(cfg);
        assert(fixed.decide(10, 64, false, {}, 64, {}).choice.block == 16);
    }
    test_auto_calibration_isolation();
    test_sampled_blocks();
    test_tail_and_capacity_guards();
    test_verify_rollback_and_swa_restore();
    test_eos_and_emit_cancellation_rollback();
    test_adaptive_lifecycle_and_bypass();
    test_prompt_lookup_and_halving();
    test_cost_policy_and_cross_bin_reset();
    test_forced_cycle_mismatch_throws();
    // Cached Probabilistic plan is invalidated when assistant == false.
    {
        DraftCosts costs;
        costs.observe(0, DraftChoice{DraftSource::Probabilistic, 4}, 10.0, 4);
        auto c = costs.choose(0, 0, false, 16, DraftSampling::Probabilistic);
        assert(c.source != DraftSource::Probabilistic);
        assert((c == DraftChoice{DraftSource::Target, 1}));
    }
    return 0;
}

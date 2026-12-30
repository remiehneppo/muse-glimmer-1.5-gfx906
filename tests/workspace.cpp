#include "workspace.hpp"
#include <cassert>
#include <iostream>

namespace {
using namespace muse;
}

int main() {
    // Realistic 8K, 128K, and 1M VRAM checks
    const size_t weights = 14400ULL << 20; // ~14.4 GiB
    {
        auto w = WorkspacePlan::create(Plan(8192, 64), weights);
        assert((w.off_x % 256) == 0);
        assert((w.off_stage_base % 256) == 0);
        assert((w.scratch_bytes % 256) == 0);
        // Ensure persistent scratch buffers do not overlap each other or stage_base
        assert(w.off_x + 64 * 6656 * 4 <= w.off_norm_out);
        assert(w.off_rng_state + 8 <= w.off_decode_pos);
        assert(w.off_decode_pos + 4 <= w.off_decode_tok);
        assert(w.off_decode_tok + 4 <= w.off_rope_freq);
        assert(w.off_rope_freq + 64 * 8 <= w.off_stage_base);
        // Ensure attention sub-arena non-overlap
        assert(w.split_states == 32 * 16 * 64);
        assert(w.off_qkvg + 64 * 8704 * 4 <= w.off_q);
        assert(w.off_q + 64 * 4096 * 4 <= w.off_attn_out);
        assert(w.off_attn_out + 64 * 4096 * 4 <= w.off_splitk_m);
        assert(w.off_splitk_m + w.split_states * 4 <= w.off_splitk_l);
        assert(w.off_splitk_l + w.split_states * 4 <= w.off_splitk_o);
        assert(w.off_splitk_o + w.split_states * 128 * 4 <= w.off_o_out);
        assert(w.off_o_out + 64 * 6656 * 4 <= w.scratch_bytes);
        // Ensure FFN sub-arena non-overlap
        assert(w.off_gate_up + 64 * 39936 * 4 <= w.off_swiglu);
        assert(w.off_swiglu + 64 * 19968 * 4 <= w.off_swiglu_peaks);
        assert(w.off_swiglu_peaks + 64 * 78 * 4 <= w.off_down);
        // Total for 8K FP16 must fit comfortably in 32 GiB MI50 (< 15.5 GiB)
        assert(w.total_required_bytes() < (16ULL << 30));
        w.check_vram(31ULL << 30);

        // OOM check rejects insufficient VRAM cleanly
        bool threw = false;
        try {
            w.check_vram(8ULL << 30);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        assert(threw);
    }

    {
        auto w128k = WorkspacePlan::create(Plan(131072, 64), weights);
        // 131072 global FP16 = ~1.625 GiB + 14.4 GiB weights -> fits in 32 GiB
        assert(w128k.total_required_bytes() < (18ULL << 30));
    }

    {
        // chunk=1 at 256, 2048/2049 boundary, 8K, and 1M: decode split-K must fit even when M=1.
        auto w256 = WorkspacePlan::create(Plan(256, 1), weights);
        assert(w256.split_states == 32 * 4);

        auto w2048 = WorkspacePlan::create(Plan(2048, 1), weights);
        assert(w2048.split_states == 32 * 16);

        auto w2049 = WorkspacePlan::create(Plan(2049, 1), weights);
        assert(w2049.split_states == 32 * 32);

        auto w8k_c1 = WorkspacePlan::create(Plan(8192, 1), weights, KvMode::GlobalQ4);
        assert(w8k_c1.split_states == 32 * 64);
        assert(w8k_c1.off_splitk_m + w8k_c1.split_states * 4 <= w8k_c1.off_splitk_l);
        assert(w8k_c1.off_splitk_l + w8k_c1.split_states * 4 <= w8k_c1.off_splitk_o);
        assert(w8k_c1.off_splitk_o + w8k_c1.split_states * 128 * 4 <= w8k_c1.off_o_out);
        assert(w8k_c1.off_o_out + 6656 * 4 <= w8k_c1.scratch_bytes);
    }

    {
        auto w128k_q4 = WorkspacePlan::create(Plan(131072, 1), weights, KvMode::GlobalQ4);
        assert(w128k_q4.split_states == 32 * kInvMaxSplits);
        auto w128k_fp16 = WorkspacePlan::create(Plan(131072, 1), weights, KvMode::Fp16);
        assert(w128k_fp16.split_states == 32 * 256);

        // chunk=16 verify batching: split_states must hold up to 16 * max_decode_splits per head.
        auto w8k_c16 = WorkspacePlan::create(Plan(8192, 16), weights, KvMode::GlobalQ4);
        assert(w8k_c16.split_states == 32 * 16 * 64);
        assert(w8k_c16.off_splitk_o + w8k_c16.split_states * 128 * 4 <= w8k_c16.off_o_out);
        assert(w8k_c16.off_o_out + 16 * 6656 * 4 <= w8k_c16.scratch_bytes);
        assert(w8k_c16.total_required_bytes() < (16ULL << 30));

        auto w32k_c16 = WorkspacePlan::create(Plan(32768, 16), weights, KvMode::GlobalQ4);
        assert(w32k_c16.split_states == 32 * 16 * kInvMaxSplits);
        assert(w32k_c16.off_splitk_o + w32k_c16.split_states * 128 * 4 <= w32k_c16.off_o_out);
        assert(w32k_c16.off_o_out + 16 * 6656 * 4 <= w32k_c16.scratch_bytes);
        assert(w32k_c16.total_required_bytes() < (17ULL << 30));

        auto w128k_c16 = WorkspacePlan::create(Plan(131072, 16), weights, KvMode::GlobalQ4);
        assert(w128k_c16.split_states == 32 * 16 * kInvMaxSplits);
        assert(w128k_c16.off_splitk_o + w128k_c16.split_states * 128 * 4 <= w128k_c16.off_o_out);
        assert(w128k_c16.off_o_out + 16 * 6656 * 4 <= w128k_c16.scratch_bytes);
        assert(w128k_c16.total_required_bytes() < (18ULL << 30));
        auto w1m_c1 = WorkspacePlan::create(Plan(1 << 20, 1), weights, KvMode::GlobalQ4);
        assert(w1m_c1.split_states == 32 * 512);
        assert(w1m_c1.off_splitk_o + w1m_c1.split_states * 128 * 4 <= w1m_c1.off_o_out);
        assert(w1m_c1.off_o_out + 6656 * 4 <= w1m_c1.scratch_bytes);

        auto w1m = WorkspacePlan::create(Plan(1 << 20, 64), weights);
        // 1M global FP16 = 13 GiB + 14.4 GiB weights -> ~27.8 GiB
        assert(w1m.split_states == 64 * 32 * 512);
        assert(w1m.kv_global_bytes >= (13ULL << 30));
        assert(w1m.total_allocated_bytes() < (30ULL << 30));

        auto w1m_q4 = WorkspacePlan::create(Plan(1 << 20, 64), weights, KvMode::GlobalQ4);
        // 1M global Q4 = 13 * 2 * 1048576 * 160 = 4,362,076,160 B (4.0625 GiB)
        assert(w1m_q4.kv_global_bytes == 4362076160ULL);
        assert(w1m_q4.kv_local_bytes == w1m.kv_local_bytes);
        assert(w1m_q4.total_required_bytes() < (20ULL << 30));
    }

    // Multi-slot KV and L1 VRAM session pool planning (ADR-0002 / P11-01)
    {
        auto w16k_1 = WorkspacePlan::create(Plan(16384, 512), weights, KvMode::GlobalQ4,
                                            256ULL << 20, 1, 0);
        // 16K, chunk=512 (ring=2560): 97.5 MiB local + 65.0 MiB global = 162.5 MiB/slot
        assert(w16k_1.kv_local_bytes == 102236160ULL);
        assert(w16k_1.kv_global_bytes == 68157440ULL);
        assert(w16k_1.kv_total_bytes == 170393600ULL);
        assert(w16k_1.batch_slots == 1);
        assert(w16k_1.kv_cache_vram_bytes == 0);

        auto w32k_1 = WorkspacePlan::create(Plan(32768, 512), weights, KvMode::GlobalQ4,
                                            256ULL << 20, 1, 0);
        // 32K, chunk=512: 97.5 MiB local + 130.0 MiB global = 227.5 MiB/slot
        assert(w32k_1.kv_total_bytes == 238551040ULL);

        for (int slots : {4, 8}) {
            size_t pool = 8192ULL << 20;
            auto wq4 = WorkspacePlan::create(Plan(16384, 512), weights, KvMode::GlobalQ4,
                                             256ULL << 20, slots, pool);
            assert(wq4.batch_slots == slots);
            assert(wq4.kv_total_bytes == size_t(slots) * w16k_1.kv_total_bytes);
            assert(wq4.kv_cache_vram_bytes == pool);
            assert(wq4.total_allocated_bytes() ==
                   wq4.weights_bytes + wq4.kv_total_bytes + pool + wq4.scratch_bytes);
            wq4.check_vram(31ULL << 30);

            auto wfp16 = WorkspacePlan::create(Plan(16384, 512), weights, KvMode::Fp16,
                                               256ULL << 20, slots, 0);
            assert(wfp16.batch_slots == slots);
            assert(wfp16.kv_local_bytes == wq4.kv_local_bytes);
            assert(wfp16.kv_global_bytes > wq4.kv_global_bytes);
        }

        // Reject invalid batch_slots
        for (int bad : {0, -1, 9}) {
            bool threw = false;
            try {
                (void)WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4,
                                            256ULL << 20, bad, 0);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            assert(threw);
        }

        // VRAM pool too large triggers check_vram error
        auto w_big_pool = WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4,
                                                256ULL << 20, 1, 20ULL << 30);
        bool pool_oom = false;
        try {
            w_big_pool.check_vram(31ULL << 30);
        } catch (const std::runtime_error &e) {
            std::string msg = e.what();
            pool_oom = msg.find("vram_cache=") != std::string::npos &&
                       msg.find("batch_slots=1") != std::string::npos;
        }
        assert(pool_oom);
    }

    // ExtraVramBudget accounting (staging + assistant + sparse)
    {
        ExtraVramBudget extra{64ULL << 20, 1800ULL << 20, 32ULL << 20};
        auto w_base = WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4);
        assert(w_base.extra_vram_bytes == 0);
        auto w_ext = WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4,
                                           256ULL << 20, 1, 0, extra);
        assert(w_ext.extra_vram_bytes == extra.total());
        assert(w_ext.total_allocated_bytes() == w_base.total_allocated_bytes() + extra.total());
        bool ext_oom = false;
        try {
            w_ext.check_vram(w_ext.total_required_bytes() - 1);
        } catch (const std::runtime_error &e) {
            ext_oom = std::string(e.what()).find("extra=1896 MiB") != std::string::npos;
        }
        assert(ext_oom);
    }

    // ExtraVramBudget includes vision_bytes and lora_bytes.
    {
        ExtraVramBudget extra{64ULL << 20, 1800ULL << 20, 32ULL << 20, 2048ULL << 20, 256ULL << 20};
        assert(extra.total() == (64ULL + 1800ULL + 32ULL + 2048ULL + 256ULL) << 20);
        auto w_base = WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4);
        auto w_ext = WorkspacePlan::create(Plan(8192, 512), weights, KvMode::GlobalQ4,
                                           256ULL << 20, 1, 0, extra);
        assert(w_ext.extra_vram_bytes == extra.total());
        assert(w_ext.total_required_bytes() == w_base.total_required_bytes() + extra.total());
    }

    // P21 serves three independent contexts within the original L1 envelope.
    for (auto mode : {KvMode::GlobalQ4, KvMode::Fp16}) {
        for (bool assistant : {false, true}) {
            const Plan plan(262144, 512);
            const ExtraVramBudget extra{64ULL << 20, assistant ? 1900ULL << 20 : 0};
            const size_t l1 = 10240ULL << 20;
            auto serve = [&](int slots, size_t bytes) {
                return WorkspacePlan::create_serve(plan, weights, mode, 256ULL << 20, slots, bytes, extra);
            };
            const auto one = serve(1, l1);
            assert(one.kv_cache_vram_bytes == l1);
            assert(serve(1, 0).kv_cache_vram_bytes == 0);
            if (mode == KvMode::GlobalQ4)
                assert(one.kv_total_bytes == (2275ULL << 19));
            for (int n : {2, 3}) {
                const auto multi = serve(n, l1);
                assert(multi.total_required_bytes() == one.total_required_bytes());
                assert(multi.off_slot_logits >= one.scratch_bytes);
                assert(multi.off_slot_logits + size_t(n) * vocab * sizeof(float) <= multi.scratch_bytes);
                assert(multi.off_rng_state + size_t(n) * sizeof(uint64_t) <= multi.off_decode_pos);
                assert(multi.off_decode_pos + size_t(n) * sizeof(int32_t) <= multi.off_decode_tok);
                assert(multi.off_decode_tok + size_t(n) * sizeof(int32_t) <= multi.off_rope_freq);
                assert(multi.slot_local_bytes() == one.kv_local_bytes);
                for (int slot = 0; slot < n; ++slot) {
                    assert(multi.slot_offset(slot) == size_t(slot) * one.kv_total_bytes);
                    assert(multi.slot_offset(slot) + multi.slot_local_bytes() + one.kv_global_bytes
                           <= multi.kv_total_bytes);
                }
                for (int invalid : {-1, n}) {
                    bool bad = false;
                    try { (void)multi.slot_offset(invalid); }
                    catch (const std::out_of_range &) { bad = true; }
                    assert(bad);
                }
                const auto debit = l1 - multi.kv_cache_vram_bytes;
                assert(debit >= size_t(n - 1) *
                       (one.kv_total_bytes + (assistant ? 40ULL << 20 : 0)));
                assert(serve(n, debit).kv_cache_vram_bytes == 0);
                for (size_t insufficient : {size_t(0), debit - WorkspacePlan::kAlign}) {
                    bool refused = false;
                    try { (void)serve(n, insufficient); }
                    catch (const std::invalid_argument &) { refused = true; }
                    assert(refused);
                }
            }
        }
    }

    // Overflow arithmetic rejection
    bool overflow_caught = false;
    try {
        (void)checked_mul(size_t(1) << 40, size_t(1) << 30);
    } catch (const std::overflow_error &) {
        overflow_caught = true;
    }
    assert(overflow_caught);

    std::cout << "workspace host tests PASS\n";
    return 0;
}

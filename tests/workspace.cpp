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
        assert(w.off_x + 64 * 6656 * 4 <= w.off_residual);
        assert(w.off_residual + 64 * 6656 * 4 <= w.off_norm_out);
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
        assert(w128k_q4.split_states == 32 * 128);
        auto w128k_fp16 = WorkspacePlan::create(Plan(131072, 1), weights, KvMode::Fp16);
        assert(w128k_fp16.split_states == 32 * 256);

        // chunk=16 verify batching: split_states must hold up to 16 * max_decode_splits per head.
        auto w8k_c16 = WorkspacePlan::create(Plan(8192, 16), weights, KvMode::GlobalQ4);
        assert(w8k_c16.split_states == 32 * 16 * 64);
        assert(w8k_c16.off_splitk_o + w8k_c16.split_states * 128 * 4 <= w8k_c16.off_o_out);
        assert(w8k_c16.off_o_out + 16 * 6656 * 4 <= w8k_c16.scratch_bytes);
        assert(w8k_c16.total_required_bytes() < (16ULL << 30));

        auto w32k_c16 = WorkspacePlan::create(Plan(32768, 16), weights, KvMode::GlobalQ4);
        assert(w32k_c16.split_states == 32 * 16 * 128);
        assert(w32k_c16.off_splitk_o + w32k_c16.split_states * 128 * 4 <= w32k_c16.off_o_out);
        assert(w32k_c16.off_o_out + 16 * 6656 * 4 <= w32k_c16.scratch_bytes);
        assert(w32k_c16.total_required_bytes() < (17ULL << 30));

        auto w128k_c16 = WorkspacePlan::create(Plan(131072, 16), weights, KvMode::GlobalQ4);
        assert(w128k_c16.split_states == 32 * 16 * 128);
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

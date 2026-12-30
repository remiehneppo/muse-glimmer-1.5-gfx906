#pragma once
#include "attention.hpp"
#include "kv_q4_kernels.hpp"
#include "plan.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace muse {

inline size_t checked_add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw std::overflow_error("workspace byte size addition overflow");
    return a + b;
}

inline size_t checked_mul(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw std::overflow_error("workspace byte size multiplication overflow");
    return a * b;
}

inline size_t align_up(size_t off, size_t align = 256) {
    if (align == 0 || (align & (align - 1)) != 0)
        throw std::invalid_argument("alignment must be a power of two");
    size_t mask = align - 1;
    return checked_add(off, mask) & ~mask;
}

enum class KvMode {
    Fp16,
    GlobalQ4,
};

inline const char *kv_mode_name(KvMode m) {
    return (m == KvMode::GlobalQ4) ? "q4" : "fp16";
}

// Optional side-allocation budget (DMA staging, DFlash weights/taps, sparse scratch)
// folded into WorkspacePlan::check_vram without changing default allocations.
struct ExtraVramBudget {
    size_t staging_bytes = 0;
    size_t assistant_bytes = 0;
    size_t sparse_bytes = 0;
    size_t vision_bytes = 0;
    size_t lora_bytes = 0;
    size_t total() const {
        return checked_add(staging_bytes, checked_add(assistant_bytes, checked_add(sparse_bytes, checked_add(vision_bytes, lora_bytes))));
    }
};

// Deterministic, overflow-checked VRAM planner for weights, FP16/Global-Q4 KV cache, and
// single-stream scratch buffers. Non-overlapping attention and FFN temporaries share `stage`.
struct WorkspacePlan {
    static constexpr size_t kAlign = 256;
    static constexpr size_t kLayers = 52;
    static constexpr size_t kLocalLayers = 39;
    static constexpr size_t kGlobalLayers = 13;
    static constexpr size_t kKVHeads = 2;
    static constexpr size_t kHeadDim = 128;
    static constexpr size_t kHidden = 6656;
    static constexpr size_t kQkvgCols = 8704;
    static constexpr size_t kQCols = 4096;
    static constexpr size_t kFfnHidden = 19968;
    static constexpr size_t kGateUpCols = 39936;
    static constexpr size_t kQHeads = 32;

    int capacity = 0;
    int chunk = 0;
    int ring = 0;
    int batch_slots = 1;
    size_t split_states = 0;
    KvMode kv_mode = KvMode::Fp16;

    size_t weights_bytes = 0;
    size_t kv_cache_vram_bytes = 0;
    ExtraVramBudget extra_vram{};
    size_t extra_vram_bytes = 0;
    size_t headroom_bytes = 256ULL << 20;

    size_t kv_local_per_layer_kv_bytes = 0;
    size_t kv_global_per_layer_kv_bytes = 0;
    size_t kv_local_bytes = 0;
    size_t kv_global_bytes = 0;
    size_t kv_total_bytes = 0;

    // Persistent scratch offsets (within scratch buffer)
    size_t off_x = 0;
    size_t off_norm_out = 0;
    size_t off_a8_codes = 0;
    size_t off_a8_sums = 0;
    size_t off_a8_sx = 0;
    size_t off_ids = 0;
    size_t off_out_id = 0;
    size_t off_rng_state = 0;
    size_t off_decode_pos = 0;
    size_t off_decode_tok = 0;
    size_t off_rope_freq = 0;

    // Stage arena (shared across disjoint lifetimes: attention vs FFN vs LM-head logits)
    size_t off_stage_base = 0;
    // Attention lifetime:
    size_t off_qkvg = 0;
    size_t off_q = 0;
    size_t off_attn_out = 0;
    size_t off_splitk_m = 0;
    size_t off_splitk_l = 0;
    size_t off_splitk_o = 0;
    size_t off_o_out = 0;
    // FFN lifetime (reuses stage_base):
    size_t off_gate_up = 0;
    size_t off_swiglu = 0;
    size_t off_swiglu_peaks = 0;
    size_t off_down = 0;
    // Logits lifetime (reuses stage_base):
    size_t off_logits = 0;

    size_t scratch_bytes = 0;
    // A slot keeps its most recent logits while another slot occupies the shared stage.
    size_t off_slot_logits = 0;
    static constexpr size_t kAssistantRingBytes = 40ULL << 20;
    static constexpr size_t kVerifySlotBytes = 18ULL << 20;
    static constexpr size_t kGraphReserveBytes = 128ULL << 20;

    size_t slot_kv_bytes() const { return kv_total_bytes / size_t(batch_slots); }
    size_t slot_local_bytes() const { return kv_local_bytes / size_t(batch_slots); }
    size_t slot_offset(int slot) const {
        if (slot < 0 || slot >= batch_slots)
            throw std::out_of_range("invalid KV slot");
        return size_t(slot) * slot_kv_bytes();
    }

    // In serve mode the L1 allocation is an envelope. Fund additional live
    // state and a conservative HIP graph allowance from it before allocating.
    static WorkspacePlan create_serve(const Plan &plan, size_t weights_bytes, KvMode kv_mode,
                                      size_t headroom_bytes, int batch_slots,
                                      size_t kv_cache_vram_bytes, ExtraVramBudget extra = {}) {
        auto w = create(plan, weights_bytes, kv_mode, headroom_bytes, batch_slots,
                        kv_cache_vram_bytes, extra);
        if (batch_slots == 1)
            return w;
        const size_t slots = size_t(batch_slots);
        const size_t ring = extra.assistant_bytes ? kAssistantRingBytes : 0;
        const size_t extra_kv = checked_mul(slots - 1, checked_add(w.slot_kv_bytes(), ring));
        const size_t verify = checked_mul(slots, kVerifySlotBytes);
        const size_t graphs = checked_mul(slots - 1, kGraphReserveBytes);
        w.off_slot_logits = w.scratch_bytes;
        const size_t logits = align_up(checked_mul(slots, size_t(vocab) * sizeof(float)));
        const size_t debit = checked_add(extra_kv, checked_add(logits, checked_add(verify, graphs)));
        if (debit > w.kv_cache_vram_bytes)
            throw std::invalid_argument("insufficient L1 budget for --batch-slots " +
                                        std::to_string(batch_slots) + ", need at least " +
                                        std::to_string(align_up(debit, 1ULL << 20) >> 20) + " MiB");
        w.kv_cache_vram_bytes -= debit;
        w.scratch_bytes = checked_add(w.scratch_bytes, logits);
        w.extra_vram_bytes = checked_add(w.extra_vram_bytes,
            checked_add(checked_mul(slots - 1, ring), checked_add(verify, graphs)));
        return w;
    }

    static WorkspacePlan create(const Plan &plan, size_t weights_bytes,
                                KvMode kv_mode = KvMode::Fp16,
                                size_t headroom_bytes = 256ULL << 20,
                                int batch_slots = 1,
                                size_t kv_cache_vram_bytes = 0,
                                ExtraVramBudget extra_vram = {}) {
        if (batch_slots < 1 || batch_slots > 8)
            throw std::invalid_argument("batch_slots must be in [1, 8]");
        WorkspacePlan w;
        w.capacity = plan.capacity;
        w.chunk = plan.chunk;
        w.ring = plan.ring;
        w.batch_slots = batch_slots;
        w.kv_mode = kv_mode;
        w.weights_bytes = align_up(weights_bytes, kAlign);
        w.kv_cache_vram_bytes = align_up(kv_cache_vram_bytes, kAlign);
        w.extra_vram = extra_vram;
        w.extra_vram_bytes = align_up(extra_vram.total(), kAlign);
        w.headroom_bytes = headroom_bytes;

        // Local SWA layers stay FP16; global layers use FP16 (512 B/tok) or Q4 (160 B/tok).
        w.kv_local_per_layer_kv_bytes = align_up(
            checked_mul(checked_mul(size_t(w.ring), kKVHeads * kHeadDim), sizeof(uint16_t)),
            kAlign);
        size_t global_bytes_per_tok = (kv_mode == KvMode::GlobalQ4)
                                          ? kKvQ4BytesPerTokenKV
                                          : checked_mul(kKVHeads * kHeadDim, sizeof(uint16_t));
        w.kv_global_per_layer_kv_bytes =
            align_up(checked_mul(size_t(w.capacity), global_bytes_per_tok), kAlign);
        w.kv_local_bytes =
            checked_mul(size_t(batch_slots),
                        checked_mul(kLocalLayers * 2, w.kv_local_per_layer_kv_bytes));
        w.kv_global_bytes =
            checked_mul(size_t(batch_slots),
                        checked_mul(kGlobalLayers * 2, w.kv_global_per_layer_kv_bytes));
        w.kv_total_bytes = checked_add(w.kv_local_bytes, w.kv_global_bytes);

        size_t m = size_t(w.chunk);
        size_t cur = 0;
        auto alloc_scratch = [&](size_t bytes) {
            size_t off = align_up(cur, kAlign);
            cur = checked_add(off, bytes);
            return off;
        };

        w.off_x = alloc_scratch(checked_mul(m, kHidden * sizeof(float)));
        w.off_norm_out = alloc_scratch(checked_mul(m, kFfnHidden * sizeof(float)));
        w.off_a8_codes = alloc_scratch(checked_mul(m, kFfnHidden * sizeof(int8_t)));
        w.off_a8_sums = alloc_scratch(checked_mul(m, (kFfnHidden / 256) * sizeof(int32_t)));
        w.off_a8_sx = alloc_scratch(checked_mul(m, sizeof(float)));
        w.off_ids = alloc_scratch(checked_mul(m, sizeof(int32_t)));
        w.off_out_id = alloc_scratch(size_t(batch_slots) * sizeof(int32_t));
        w.off_rng_state = alloc_scratch(size_t(batch_slots) * sizeof(uint64_t));
        w.off_decode_pos = alloc_scratch(size_t(batch_slots) * sizeof(int32_t));
        w.off_decode_tok = alloc_scratch(size_t(batch_slots) * sizeof(int32_t));
        w.off_rope_freq = alloc_scratch(64 * sizeof(double));

        w.off_stage_base = align_up(cur, kAlign);

        // Attention sub-arena
        size_t attn_cur = w.off_stage_base;
        auto alloc_attn = [&](size_t bytes) {
            size_t off = align_up(attn_cur, kAlign);
            attn_cur = checked_add(off, bytes);
            return off;
        };
        w.off_qkvg = alloc_attn(checked_mul(m, kQkvgCols * sizeof(float)));
        w.off_q = alloc_attn(checked_mul(m, kQCols * sizeof(float)));
        w.off_attn_out = alloc_attn(checked_mul(m, kQCols * sizeof(float)));
        // Prefill and M=1 reuse the same partial buffers on one stream.
        const auto decode = adaptive_splits(plan.capacity - 1, kv_mode == KvMode::GlobalQ4, kInvShiftMax);
        size_t prefill = checked_mul(m, size_t(prefill_splits(plan.capacity - 1)));
        size_t single = size_t(std::max(decode.local, decode.global));
        size_t verify = checked_mul(std::min<size_t>(m, size_t(16)), single);
        w.split_states = checked_mul(kQHeads, std::max(prefill, verify));
        w.off_splitk_m = alloc_attn(checked_mul(w.split_states, sizeof(float)));
        w.off_splitk_l = alloc_attn(checked_mul(w.split_states, sizeof(float)));
        w.off_splitk_o = alloc_attn(checked_mul(w.split_states, kHeadDim * sizeof(float)));
        w.off_o_out = alloc_attn(checked_mul(m, kHidden * sizeof(float)));

        // FFN sub-arena (reuses stage_base)
        size_t ffn_cur = w.off_stage_base;
        auto alloc_ffn = [&](size_t bytes) {
            size_t off = align_up(ffn_cur, kAlign);
            ffn_cur = checked_add(off, bytes);
            return off;
        };
        w.off_gate_up = alloc_ffn(checked_mul(m, kGateUpCols * sizeof(float)));
        w.off_swiglu = alloc_ffn(checked_mul(m, kFfnHidden * sizeof(float)));
        w.off_swiglu_peaks = alloc_ffn(checked_mul(m, (kFfnHidden / 256) * sizeof(float)));
        w.off_down = alloc_ffn(checked_mul(m, kHidden * sizeof(float)));

        // Logits sub-arena (reuses stage_base)
        w.off_logits = w.off_stage_base;
        size_t logits_end =
            checked_add(w.off_logits, checked_mul(m, size_t(vocab) * sizeof(float)));

        size_t stage_end = std::max({attn_cur, ffn_cur, logits_end});
        w.scratch_bytes = align_up(stage_end, kAlign);
        return w;
    }

    size_t total_allocated_bytes() const {
        return checked_add(
            weights_bytes,
            checked_add(kv_total_bytes,
                        checked_add(kv_cache_vram_bytes,
                                    checked_add(extra_vram_bytes, scratch_bytes))));
    }

    size_t total_required_bytes() const {
        return checked_add(total_allocated_bytes(), headroom_bytes);
    }

    void check_vram(size_t free_vram_bytes) const {
        size_t req = total_required_bytes();
        if (req > free_vram_bytes) {
            throw std::runtime_error(
                "insufficient VRAM: required " + std::to_string(req >> 20) +
                " MiB (weights=" + std::to_string(weights_bytes >> 20) +
                " MiB, kv=" + std::to_string(kv_total_bytes >> 20) +
                " MiB, vram_cache=" + std::to_string(kv_cache_vram_bytes >> 20) +
                " MiB, scratch=" + std::to_string(scratch_bytes >> 20) +
                (extra_vram_bytes > 0
                     ? " MiB, extra=" + std::to_string(extra_vram_bytes >> 20)
                     : std::string()) +
                " MiB, headroom=" + std::to_string(headroom_bytes >> 20) +
                " MiB, batch_slots=" + std::to_string(batch_slots) + "), available " +
                std::to_string(free_vram_bytes >> 20) + " MiB");
        }
    }
};

} // namespace muse

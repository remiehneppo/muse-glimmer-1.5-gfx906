#pragma once
#include <bit>
#include <stdexcept>
#include "plan.hpp"

namespace muse {
// A chunk already has parallelism across query tokens. Bound its scratch by using
// one global partition per 2048 keys and one partition for the whole SWA window.
constexpr int kPartitionKeys = 2048;
constexpr int prefill_splits(int last_pos) {
    return last_pos / kPartitionKeys + 1;
}

// `global_seg` > 0 selects the batch-invariant fixed-segment Global Q4 schedule: `global`
// segments of `global_seg` keys each, whatever the row position inside a verify block.
struct AttentionSplits {
    int local, global;
    int global_seg = 0;
    bool operator==(const AttentionSplits &) const = default;
};

// From this position Global Q4 decode and verify use octave-sized fixed segments. A segment
// holds a power of two keys, so 2^(shift-1)..2^shift segments are active at any position while
// the grid stays at 2^shift for the whole octave. Each query row masks its own tail, so M=1 and
// M=16 agree bit for bit. Partial outputs grow with 2^shift: more segments speed up plain decode,
// fewer speed up 16-row verify. The shift also fixes the FP32 reduction order, so every run that
// is compared token for token (target, lookup, DFlash) must use the same one.
constexpr int kInvMinPos = 16384;
constexpr int kInvShiftDefault = 8;
constexpr int kInvShiftMax = 9;
constexpr int kInvMaxSplits = 1 << kInvShiftMax;
constexpr int inv_segment_keys(int pos, int shift = kInvShiftDefault) {
    const int bw = int(std::bit_width(unsigned(pos) + 1u));
    return bw <= shift ? 1 : (1 << (bw - shift));
}

// Trim only whole Wave64 tiles of empty states. Keep segment boundaries, row
// order and the full workspace bound intact even when the grid shrinks at 2^n.
constexpr AttentionSplits compact_inv_splits(int pos, AttentionSplits splits) {
    if (splits.global_seg) {
        const int active = pos / splits.global_seg + 1;
        const int compacted = ((active + 63) / 64) * 64;
        if (compacted < splits.global) splits.global = compacted;
    }
    return splits;
}

// M=1 needs independent KV workgroups. Keep each grid stable across many steps
// for HIP Graph replay. The SWA window stops growing after 2048 keys.
constexpr AttentionSplits adaptive_splits(int pos, bool global_q4 = false,
                                          int inv_shift = kInvShiftDefault) {
    if (pos < 32)
        return {1, 1};
    if (pos < 512)
        return {4, 4};
    if (pos < 1024)
        return {8, 8};
    if (pos < 2048)
        return {16, 16};
    if (pos < 4096)
        return {32, 32};
    if (pos < 16384)
        return {32, 64};
    if (global_q4 && pos >= kInvMinPos)
        return {32, 1 << inv_shift, inv_segment_keys(pos, inv_shift)};
    // FP16 Global keeps the proportional schedule and delays the extra partial writes.
    if (pos < 65536)
        return {32, 128};
    if (pos < 262144)
        return {32, 256};
    return {32, 512};
}

// Split-K changes the FP32 reduction order. Preserve the original schedule by
// default and for prefill. Speculative verification uses the decode schedule per query.
constexpr AttentionSplits attention_splits(int pos, int m, bool adaptive, bool global_q4 = false,
                                           int inv_shift = kInvShiftDefault) {
    if (adaptive && m == 1)
        return adaptive_splits(pos, global_q4, inv_shift);
    return {1, prefill_splits(pos + m - 1)};
}

struct KeySpan {
    int first, length;
};

// The visible interval fits in the ring. At most one wrap is possible, even after a full append.
struct KeyRanges {
    KeySpan first, second;
};
#ifdef __HIPCC__
__host__ __device__
#endif
    inline KeySpan key_span(int pos, bool local, int segment, int splits) {
    int start = local && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int begin = start + count * segment / splits;
    int end = start + count * (segment + 1) / splits;
    return {begin, end - begin};
}
#ifdef __HIPCC__
__host__ __device__
#endif
    inline KeyRanges key_ranges(int pos, int slots, bool local, int segment, int splits) {
    auto [begin, total] = key_span(pos, local, segment, splits);
    int offset = local ? begin % slots : begin;
    int n = total < slots - offset ? total : slots - offset;
    return {{offset, n}, {0, total - n}};
}
// Bounded block-sparse Global prefill constants & pure host-side config (P15-06).
constexpr int kSparseKeys = 64;
constexpr int kSparseMaxBlocks = 4096;
constexpr int kSparseListStride = 289;
constexpr int kSparseMaxGroups = 512;
constexpr int kSparseMaxSel = kSparseListStride - 1;
constexpr int kSparseRecent = 8;
constexpr int kSparseSplits = 8;
constexpr int kSparseMinPos = 16384;
constexpr int kSparseRowsPerGroup = 4; // TileQ of the 512-thread FA2 kernel

constexpr int sparse_budget(int pos) {
    return pos < 32768 ? 128 : pos < 65536 ? 192 : 256;
}
static_assert(sparse_budget(32767) == 128 && sparse_budget(32768) == 192 &&
              sparse_budget(65535) == 192 && sparse_budget(65536) == 256);

struct SparseConfig {
    int topk = 0;
    int rows = kSparseRowsPerGroup;
    bool adaptive = false;
    unsigned dense_mask = 0;

    constexpr int budget(int pos) const { return adaptive ? sparse_budget(pos) : topk; }
    constexpr bool enabled(int pos, int m, int global_layer) const {
        return pos >= kSparseMinPos && m >= 128 && !(dense_mask & (1u << global_layer));
    }
    constexpr int blocks_per_split(int pos, int m) const {
        int bound = 2 + kSparseRecent + (m + kSparseKeys - 1) / kSparseKeys + 1 + budget(pos);
        return (bound + kSparseSplits - 1) / kSparseSplits;
    }
    inline void validate(int capacity, int chunk, int global_layers) const {
        if (global_layers <= 0 || global_layers >= 32)
            throw std::invalid_argument("--sparse-global-layers must be in [1, 31]");
        if (dense_mask >= (1u << global_layers))
            throw std::invalid_argument("--sparse-dense-mask exceeds Global layer count");
        if (rows != 1 && rows != 2 && rows != 4)
            throw std::invalid_argument("--sparse-rows must be 1, 2 or 4");
        // Forced blocks (sink, recent, the chunk and its straddled neighbor) plus top-k must fit.
        if (topk < 1 ||
            topk > kSparseMaxSel - 3 - kSparseRecent - (chunk + kSparseKeys - 1) / kSparseKeys)
            throw std::invalid_argument(
                "--sparse-prefill: top-k blocks plus forced blocks exceed 288");
        if (capacity > kSparseMaxBlocks * kSparseKeys)
            throw std::invalid_argument("--sparse-prefill supports capacity up to 262144");
        if (chunk > 512)
            throw std::invalid_argument("--sparse-prefill supports chunks up to 512 tokens");
    }
};

enum class AttentionKernelKind { Ordered, Prefill, Fa2Inv, Wave, WaveVerify, SparseFa2 };
enum class AttentionReducerKind { None, Short, Long, FusedA8 };

struct AttentionPolicy {
    bool adaptive = false;
    bool global_q4 = false;
    int inv_shift = kInvShiftDefault;
    bool inv_compact = false;
    bool qk_int8 = false;
    bool has_lora = false;
    bool sparse_enabled = false;
    SparseConfig sparse{};
};

constexpr AttentionSplits resolve_attention_splits(int pos, int m, const AttentionPolicy &policy) {
    auto s = attention_splits(pos, m, policy.adaptive, policy.global_q4, policy.inv_shift);
    return (policy.inv_compact && m == 1) ? compact_inv_splits(pos, s) : s;
}

constexpr AttentionReducerKind select_attention_reducer(bool decode_m1, int splits,
                                                        bool allow_fused_a8 = false,
                                                        bool has_lora = false) {
    if (decode_m1 && allow_fused_a8 && splits == 4 && !has_lora)
        return AttentionReducerKind::FusedA8;
    if (splits <= 1)
        return AttentionReducerKind::None;
    if (decode_m1 && splits >= 256 && (splits % 64) == 0)
        return AttentionReducerKind::Long;
    return AttentionReducerKind::Short;
}

struct AttentionBatchStep {
    int offset = 0;
    int rows = 0;
    int splits = 1;
    int seg_keys = 0;
    AttentionKernelKind kernel = AttentionKernelKind::Ordered;
    AttentionReducerKind reducer = AttentionReducerKind::None;
    bool fast_prefill = false;
    bool operator==(const AttentionBatchStep &) const = default;
};

// Unified host-testable attention step planner driving MuseEngine and attention.hip.cpp.
constexpr AttentionBatchStep next_attention_step(int pos, int total_m, int first, bool local,
                                                 bool verify, int global_layer_idx,
                                                 const AttentionPolicy &policy) {
    if (first == 0 && !local && !verify && policy.adaptive && policy.global_q4 &&
        policy.sparse_enabled && policy.sparse.enabled(pos, total_m, global_layer_idx)) {
        return {0,
                total_m,
                kSparseSplits,
                policy.sparse.blocks_per_split(pos, total_m),
                AttentionKernelKind::SparseFa2,
                AttentionReducerKind::Short,
                false};
    }
    const bool decode_m1 = (total_m == 1 && !verify);
    const auto schedule = verify ? resolve_attention_splits(pos + first, 1, policy)
                                 : resolve_attention_splits(pos, total_m, policy);
    const int splits = local ? schedule.local : schedule.global;
    const int seg_keys = local ? 0 : schedule.global_seg;
    int rows = total_m - first;
    if (verify) {
        if (rows > 16)
            rows = 16;
        while (rows > 1 && resolve_attention_splits(pos + first + rows - 1, 1, policy) != schedule)
            --rows;
    }
    AttentionKernelKind kernel = AttentionKernelKind::Ordered;
    if (rows > 1) {
        if (verify && policy.adaptive && splits > 1)
            kernel = (policy.global_q4 && !local && seg_keys > 0) ? AttentionKernelKind::Fa2Inv
                                                                  : AttentionKernelKind::WaveVerify;
        else if (verify)
            kernel = AttentionKernelKind::Ordered;
        else
            kernel = AttentionKernelKind::Prefill;
    } else if (policy.adaptive && splits > 1) {
        kernel = (policy.global_q4 && !local && seg_keys > 0) ? AttentionKernelKind::Fa2Inv
                                                              : AttentionKernelKind::Wave;
    }
    const auto reducer = select_attention_reducer(decode_m1, splits, decode_m1, policy.has_lora);
    return {first,
            rows,
            splits,
            seg_keys,
            kernel,
            reducer,
            kernel == AttentionKernelKind::Prefill && policy.adaptive};
}

// Bound both products in key_span so the device can use 32-bit division.
static_assert(int64_t(max_context) * prefill_splits(max_context - 1) <= INT32_MAX);
static_assert(int64_t(window) * adaptive_splits(max_context - 1).local <= INT32_MAX);
static_assert(int64_t(max_context) * adaptive_splits(max_context - 1).global <= INT32_MAX);
} // namespace muse

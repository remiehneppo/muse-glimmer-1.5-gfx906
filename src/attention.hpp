#pragma once
#include <bit>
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
    return 1 << (std::bit_width(unsigned(pos) + 1u) - shift);
}

// Trim only whole Wave64 tiles of empty states. Keep segment boundaries, row
// order and the full workspace bound intact even when the grid shrinks at 2^n.
constexpr AttentionSplits compact_inv_splits(int pos, AttentionSplits splits) {
    if (splits.global_seg) {
        const int active = pos / splits.global_seg + 1;
        splits.global = ((active + 63) / 64) * 64;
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
// Bound both products in key_span so the device can use 32-bit division.
static_assert(int64_t(max_context) * prefill_splits(max_context - 1) <= INT32_MAX);
static_assert(int64_t(window) * adaptive_splits(max_context - 1).local <= INT32_MAX);
static_assert(int64_t(max_context) * adaptive_splits(max_context - 1).global <= INT32_MAX);
} // namespace muse

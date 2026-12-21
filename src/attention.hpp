#pragma once
#include "model.hpp"

namespace muse {
constexpr int segment_size = 2048;
constexpr int decode_splits(int pos) {
    return pos / segment_size + 1;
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
    inline KeyRanges key_ranges(int pos, int slots, bool local, int segment, int splits) {
    int start = local && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int begin = start + count * segment / splits;
    int end = start + count * (segment + 1) / splits;
    int offset = local ? begin % slots : begin;
    int total = end - begin;
    int n = total < slots - offset ? total : slots - offset;
    return {{offset, n}, {0, total - n}};
}
static_assert(int64_t(max_context) * decode_splits(max_context - 1) <= INT32_MAX);
} // namespace muse

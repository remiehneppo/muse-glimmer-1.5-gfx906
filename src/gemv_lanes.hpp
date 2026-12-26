#pragma once
#include "bench_input.hpp"

namespace muse {
template <unsigned Lanes>
#ifdef __HIP__
__host__ __device__
#endif
inline int32_t packed_dot(const uint32_t *codes, const uint32_t *a) {
    static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32 || Lanes == 64);
    constexpr unsigned width = Lanes < 32 ? 32 / Lanes : 1;
    uint32_t words[width];
    __builtin_memcpy(words, __builtin_assume_aligned(codes, sizeof(words)), sizeof(words));
    int32_t dot = 0;
    for (unsigned j = 0; j < width; ++j)
        dot += lane_dot(words[j], a[2 * j], a[2 * j + 1]);
    return dot;
}
} // namespace muse

#pragma once
#include "unpack.hpp"

namespace muse {
// Independent scalar check in column order, before offset and scale.
inline int32_t reference_dot(const uint32_t *words, const int8_t *a) {
    int32_t total = 0;
    for (unsigned i = 0; i < 256; ++i) {
        unsigned shift = (i % 4) * 8 + ((i / 4) % 2) * 4;
        int q = (words[i / 8] >> shift) & 15;
        total += q * a[i];
    }
    return total;
}

#ifdef __HIP__
__host__ __device__
#endif
inline int32_t lane_dot(uint32_t word, uint32_t a0, uint32_t a1) {
    auto [low, high] = unpack_word(word);
#ifdef __HIP_DEVICE_COMPILE__
    int dot = __builtin_amdgcn_sdot4(a0, low, 0, false);
    return __builtin_amdgcn_sdot4(a1, high, dot, false);
#else
    int32_t dot = 0;
    for (int b = 0; b < 32; b += 8) {
        dot += int8_t(a0 >> b) * int8_t(low >> b);
        dot += int8_t(a1 >> b) * int8_t(high >> b);
    }
    return dot;
#endif
}
} // namespace muse

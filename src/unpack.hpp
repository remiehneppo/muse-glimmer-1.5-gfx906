#pragma once
#include <cstdint>

namespace muse {
struct alignas(8) Codes8 {
    uint32_t lo, hi;
};
static_assert(sizeof(Codes8) == 8);

#ifdef __HIP__
__host__ __device__
#endif
inline Codes8 unpack_word(uint32_t word) {
    constexpr uint32_t mask = 0x0f0f0f0f;
    return {word & mask, (word >> 4) & mask};
}

// Input starts on a 16-byte boundary. Each row holds 32 words per W4 group.
template <unsigned Width>
#ifdef __HIP__
__host__ __device__
#endif
inline void unpack_tile(const uint32_t *src, Codes8 *dst, unsigned words, unsigned thread) {
    static_assert(Width == 1 || Width == 2 || Width == 4);
    unsigned first = thread * Width;
    if (first >= words)
        return;
    uint32_t tile[Width];
    __builtin_memcpy(tile, __builtin_assume_aligned(src + first, sizeof(tile)), sizeof(tile));
    for (unsigned i = 0; i < Width; ++i)
        dst[first + i] = unpack_word(tile[i]);
}
} // namespace muse

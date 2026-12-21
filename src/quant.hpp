#pragma once
#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#define MUSE_HD __host__ __device__
#else
#define MUSE_HD
#endif

namespace muse {
struct alignas(4) Q4 {
    _Float16 d, dmin;
    uint8_t meta[12], codes[128];
};
struct alignas(4) A8 {
    _Float16 dx;
    int16_t sum;
    int8_t codes[32];
};
struct KV8 {
    _Float16 dx;
    int8_t codes[32];
};
static_assert(sizeof(Q4) == 144 && sizeof(A8) == 36 && sizeof(KV8) == 34);

struct Factors {
    uint8_t scale, min;
};
MUSE_HD inline Factors factors(const Q4 &w, int g) {
    const auto *m = w.meta;
    if (g < 4)
        return {uint8_t(m[g] & 63), uint8_t(m[g + 4] & 63)};
    return {uint8_t((m[g + 4] & 15) | ((m[g - 4] >> 6) << 4)),
            uint8_t((m[g + 4] >> 4) | ((m[g] >> 6) << 4))};
}
MUSE_HD inline float decode(const Q4 &w, int i) {
    int g = i / 32;
    auto f = factors(w, g);
    int q = (w.codes[(g / 2) * 32 + i % 32] >> (4 * (g % 2))) & 15;
    return float(w.d) * f.scale * q - float(w.dmin) * f.min;
}
MUSE_HD inline float corrected(float d, float dm, Factors f, const A8 &x, int dot) {
    float dx = float(x.dx);
    return (d * f.scale) * dx * dot - (dm * f.min) * (dx * x.sum);
}

// Three aligned regions. Pack pairs in [pair, K/256, row-in-pair] order.
struct Scales {
    _Float16 d, dmin;
};
struct Packed {
    uint8_t *data;
    Factors *meta;
    Scales *scales;
    void put(int i, const Q4 &w) {
        memcpy(data + 128 * i, w.codes, 128);
        for (int g = 0; g < 8; ++g)
            meta[8 * i + g] = factors(w, g);
        scales[i] = {w.d, w.dmin};
    }
    Q4 unpack(int i) const {
        Q4 w{};
        w.d = scales[i].d;
        w.dmin = scales[i].dmin;
        memcpy(w.codes, data + 128 * i, 128);
        for (int g = 0; g < 4; ++g) {
            auto a = meta[8 * i + g], b = meta[8 * i + g + 4];
            w.meta[g] = a.scale | (b.scale >> 4) << 6;
            w.meta[g + 4] = a.min | (b.min >> 4) << 6;
            w.meta[g + 8] = (b.scale & 15) | (b.min << 4);
        }
        return w;
    }
};
static_assert(sizeof(Factors) == 2 && sizeof(Scales) == 4);
} // namespace muse
#undef MUSE_HD

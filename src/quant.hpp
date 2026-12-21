#pragma once
#include <cstddef>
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
MUSE_HD inline Factors factors(const uint8_t *m, int g) {
    if (g < 4)
        return {uint8_t(m[g] & 63), uint8_t(m[g + 4] & 63)};
    return {uint8_t((m[g + 4] & 15) | ((m[g - 4] >> 6) << 4)),
            uint8_t((m[g + 4] >> 4) | ((m[g] >> 6) << 4))};
}
MUSE_HD inline Factors factors(const Q4 &w, int g) {
    return factors(w.meta, g);
}
struct Group {
    const uint8_t *codes;
    float alpha, beta;
    MUSE_HD float apply(const A8 &x, int dot) const {
        float dx = float(x.dx);
        return alpha * dx * dot - beta * (dx * x.sum);
    }
};
MUSE_HD inline Group group(const Q4 *w, size_t i, int g) {
    auto f = factors(w[i], g);
    return {w[i].codes, float(w[i].d) * f.scale, float(w[i].dmin) * f.min};
}
MUSE_HD inline float decode(const Q4 &w, int i) {
    int g = i / 32;
    auto f = factors(w, g);
    int q = (w.codes[(g / 2) * 32 + i % 32] >> (4 * (g % 2))) & 15;
    return float(w.d) * f.scale * q - float(w.dmin) * f.min;
}
// Three aligned regions. Pack pairs in [pair, K/256, row-in-pair] order.
struct Scales {
    _Float16 d, dmin;
};
struct Packed {
    uint8_t *data;
    Factors *meta;
    Scales *scales;
    static constexpr size_t bytes = 148;
    static Packed view(uint8_t *base, size_t count) {
        return {base, reinterpret_cast<Factors *>(base + 128 * count),
                reinterpret_cast<Scales *>(base + 144 * count)};
    }
    void put(size_t i, const Q4 &w) {
        memcpy(data + 128 * i, w.codes, 128);
        for (int g = 0; g < 8; ++g)
            meta[8 * i + g] = factors(w, g);
        scales[i] = {w.d, w.dmin};
    }
    Q4 unpack(size_t i) const {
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
MUSE_HD inline Group group(Packed w, size_t i, int g) {
    auto f = w.meta[8 * i + g];
    auto d = w.scales[i];
    return {w.data + 128 * i, float(d.d) * f.scale, float(d.dmin) * f.min};
}
MUSE_HD inline size_t paired_index(int row, int blocks, int b) {
    return (size_t(row / 2) * blocks + b) * 2 + row % 2;
}
static_assert(sizeof(Factors) == 2 && sizeof(Scales) == 4);
} // namespace muse
#undef MUSE_HD

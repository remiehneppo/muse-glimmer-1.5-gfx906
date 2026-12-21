#pragma once
#include "quant.hpp"
#include <cmath>
#include <stdexcept>

#ifdef __HIPCC__
#define TEST_HD __host__ __device__
#else
#define TEST_HD
#endif

namespace muse {
// The benchmark keeps row order and launch count fixed for B, C and E.
struct Split {
    struct Header {
        _Float16 d, dmin;
        uint8_t meta[12];
    };
    static_assert(sizeof(Header) == 16 && offsetof(Q4, codes) == sizeof(Header));
    uint8_t *data;
    Header *headers;
    static constexpr size_t bytes = 144;
    static Split view(uint8_t *base, size_t count) {
        return {base, reinterpret_cast<Header *>(base + 128 * count)};
    }
    void put(size_t i, const Q4 &w) {
        memcpy(data + 128 * i, w.codes, 128);
        memcpy(headers + i, &w, 16);
    }
    Q4 unpack(size_t i) const {
        Q4 w;
        memcpy(&w, headers + i, 16);
        memcpy(w.codes, data + 128 * i, 128);
        return w;
    }
};

TEST_HD inline Group group(Split w, size_t i, int g) {
    const auto &h = w.headers[i];
    auto f = factors(h.meta, g);
    return {w.data + 128 * i, float(h.d) * f.scale, float(h.dmin) * f.min};
}

template <class T> struct Folded {
    struct Pair {
        T alpha, beta;
    };
    static_assert(sizeof(Pair) == 2 * sizeof(T));
    uint8_t *data;
    Pair *pairs;
    static constexpr size_t bytes = 128 + 8 * sizeof(Pair);
    static Folded view(uint8_t *base, size_t count) {
        return {base, reinterpret_cast<Pair *>(base + 128 * count)};
    }
    void put(size_t i, const Q4 &w) {
        memcpy(data + 128 * i, w.codes, 128);
        for (int g = 0; g < 8; ++g) {
            auto v = group(&w, 0, g);
            Pair pair{T(v.alpha), T(v.beta)};
            if (!std::isfinite(float(pair.alpha)) || !std::isfinite(float(pair.beta)))
                throw std::overflow_error("nonfinite folded coefficient");
            pairs[i * 8 + g] = pair;
        }
    }
};

template <class T> TEST_HD inline Group group(Folded<T> w, size_t i, int g) {
    auto pair = w.pairs[i * 8 + g];
    return {w.data + 128 * i, float(pair.alpha), float(pair.beta)};
}
static_assert(Folded<_Float16>::bytes == 160 && Folded<float>::bytes == 192);
} // namespace muse
#undef TEST_HD

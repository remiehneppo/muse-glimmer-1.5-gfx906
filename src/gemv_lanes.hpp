#pragma once
#include "bench_input.hpp"
#include <iomanip>
#include <ostream>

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

template <unsigned Lanes>
std::vector<float> simulate_lanes(const GemvInput &in) {
    constexpr unsigned subgroup = Lanes < 32 ? Lanes : 32;
    constexpr unsigned width = 32 / subgroup;
    constexpr unsigned step = Lanes / subgroup;
    unsigned groups = in.k / 256;
    if (groups % step || in.n % (128 / Lanes) || reinterpret_cast<uintptr_t>(in.codes.data()) % (width * sizeof(uint32_t)))
        throw std::runtime_error("invalid shape or alignment for GEMV");
    std::vector<uint32_t> a(in.k / 4);
    std::memcpy(a.data(), in.a.data(), in.k);
    std::vector<float> out(in.n);
    for (unsigned row = 0; row < in.n; ++row) {
        float total = 0;
        for (unsigned g = 0; g < groups; g += step) {
            int32_t partial[Lanes];
            for (unsigned l = 0; l < Lanes; ++l) {
                unsigned word = g * 32 + l * width;
                partial[l] = packed_dot<Lanes>(in.codes.data() + row * groups * 32 + word,
                                               a.data() + 2 * word);
            }
            for (unsigned d = subgroup / 2; d; d /= 2)
                for (unsigned h = 0; h < step; ++h)
                    for (unsigned i = h * subgroup; i < h * subgroup + d; ++i)
                        partial[i] += partial[i + d];
            for (unsigned h = 0; h < step; ++h) {
                unsigned j = row * groups + g + h;
                int dot = partial[h * subgroup];
                in.check_dot(j, dot);
                auto p = in.params[j];
                total += (dot + in.sums[g + h] * float(p.offset)) * float(p.scale);
            }
        }
        out[row] = total * in.sx;
    }
    return out;
}

template <unsigned Lanes>
void check_lanes(const GemvInput &in, std::ostream &report) {
    auto actual = simulate_lanes<Lanes>(in);
    auto own = error(actual, in.grouped), meta = error(actual, in.meta);
    if (own.max_abs != 0)
        throw std::runtime_error("lane layout changed grouped output");
    report << std::setprecision(17) << "{\"backend\":\"cpu\",\"revision\":" << json_string(MUSE_REVISION)
           << ",\"seed\":" << in.seed << ",\"n\":" << in.n << ",\"k\":" << in.k
           << ",\"lanes\":" << Lanes << ",\"load_bits\":" << (Lanes < 32 ? 1024 / Lanes : 32)
           << ",\"dots_checked\":" << in.params.size() << ",\"rel_l2\":" << own.rel_l2
           << ",\"max_abs\":" << own.max_abs << ",\"meta_rel_l2\":" << meta.rel_l2
           << ",\"meta_max_abs\":" << meta.max_abs << "}\n";
}
} // namespace muse

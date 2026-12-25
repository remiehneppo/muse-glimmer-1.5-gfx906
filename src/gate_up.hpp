#pragma once
#include "bench_input.hpp"
#include <iomanip>
#include <ostream>
#include <type_traits>

namespace muse {
inline void require_gate_up(const GemvInput &in) {
    if (find_shape(1, in.n, in.k)->op != "gate_up")
        throw std::invalid_argument("expected interleaved gate_up case");
}

// One half-wave per pair. Both branches consume the same eight A8 columns.
template <Mode mode>
void gate_up_cpu(const uint32_t *codes, const Params *params, const int8_t *a,
                 const int32_t *sums, float sx, unsigned groups, unsigned pairs, float *out) {
    static_assert(mode == Meta || mode == Lut || mode == Grouped);
    for (unsigned block = 0; block < pairs; block += 4)
        for (unsigned slot = 0; slot < 4; ++slot) {
            unsigned pair = block + slot;
            if (pair >= pairs) continue;
            float total[2]{};
            for (unsigned g = 0; g < groups; ++g) {
                unsigned j = 2 * pair * groups + g;
                auto weight = [&](unsigned b, unsigned q) {
                    auto p = params[j + b * groups];
                    auto bits = std::bit_cast<uint32_t>((q + float(p.offset)) * float(p.scale));
                    bits += 0x7fff + ((bits >> 16) & 1);
                    return std::bit_cast<float>(bits & 0xffff0000u);
                };
                float table[2][16];
                if constexpr (mode == Lut)
                    for (unsigned b : {0u, 1u})
                        for (unsigned q = 0; q < 16; ++q)
                            table[b][q] = weight(b, q);
                using Acc = std::conditional_t<mode == Grouped, int32_t, float>;
                Acc partial[2][32]{};
                for (unsigned l = 0; l < 32; ++l) {
                    uint32_t x[2];
                    std::memcpy(x, a + g * 256 + l * 8, sizeof(x));
                    for (unsigned b : {0u, 1u}) {
                        uint32_t w = codes[(j + b * groups) * 32 + l];
                        if constexpr (mode == Grouped)
                            partial[b][l] = lane_dot(w, x[0], x[1]);
                        else
                            for (unsigned i = 0; i < 8; ++i) {
                                unsigned q = (w >> (8 * (i % 4) + 4 * (i / 4))) & 15;
                                float v = mode == Lut ? table[b][q] : weight(b, q);
                                partial[b][l] += v * int8_t(x[i / 4] >> (8 * (i % 4)));
                            }
                    }
                }
                for (unsigned b : {0u, 1u}) {
                    for (unsigned d = 16; d; d /= 2)
                        for (unsigned l = 0; l < d; ++l)
                            partial[b][l] += partial[b][l + d];
                    if constexpr (mode == Grouped) {
                        auto p = params[j + b * groups];
                        total[b] += (partial[b][0] + sums[g] * float(p.offset)) * float(p.scale);
                    } else total[b] += partial[b][0];
                }
            }
            for (unsigned b : {0u, 1u})
                out[2 * pair + b] = total[b] * sx;
        }
}

inline void verify_pair(const GemvInput &in, Mode mode, const std::vector<float> &out,
                        const std::vector<float> &independent, std::ostream &report) {
    if (out.size() != in.n || independent.size() != in.n)
        throw std::invalid_argument("invalid gate/up output length");
    for (unsigned b : {0u, 1u}) {
        std::vector<float> values, meta, own;
        for (unsigned i = b; i < in.n; i += 2) {
            if (std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(independent[i]))
                throw std::runtime_error("gate/up bit mismatch at row " + std::to_string(i));
            values.push_back(out[i]);
            meta.push_back(in.meta[i]);
            own.push_back(mode == Grouped ? in.grouped[i] : in.meta[i]);
        }
        auto err = error(values, meta);
        if (error(values, own).rel_l2 >= 1e-5)
            throw std::runtime_error("gate/up reference mismatch");
        const char *name = b ? "up" : "gate";
        report << std::setprecision(17) << ",\"" << name << "_meta_rel_l2\":" << err.rel_l2
               << ",\"" << name << "_meta_max_abs\":" << err.max_abs;
    }
}
} // namespace muse

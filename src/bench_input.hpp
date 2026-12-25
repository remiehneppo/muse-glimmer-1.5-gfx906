#pragma once
#include "bench_stats.hpp"
#include "catalog.hpp"
#include "group_dot.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>

namespace muse {
struct Params {
    _Float16 scale, offset;
};
static_assert(sizeof(Params) == 4 && std::endian::native == std::endian::little);

struct GemvInput {
    uint32_t seed, n, k;
    float sx;
    std::vector<int8_t> a;
    std::vector<int32_t> sums;
    std::vector<uint32_t> codes;
    std::vector<Params> params;
    std::vector<float> meta, grouped;

    explicit GemvInput(const char *path) {
        std::ifstream f(path, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        char tag[48];
        f.read(tag, sizeof(tag));
        if (std::string_view(tag, 48) != "MIGEMV01" MUSE_REVISION)
            throw std::runtime_error("unexpected input format or model revision");
        auto read = [&](auto *ptr, size_t count) {
            f.read(reinterpret_cast<char *>(ptr), sizeof(*ptr) * count);
        };
        read(&seed, 1);
        read(&n, 1);
        read(&k, 1);
        if (!find_shape(1, n, k))
            throw std::runtime_error("unexpected GEMV shape");
        a.resize(k);
        sums.resize(k / 256);
        read(a.data(), a.size());
        read(sums.data(), sums.size());
        read(&sx, 1);
        if (!std::isfinite(sx) || sx <= 0 || std::find(a.begin(), a.end(), -128) != a.end())
            throw std::runtime_error("invalid A8");
        for (size_t g = 0; g < sums.size(); ++g)
            if (std::accumulate(a.begin() + 256 * g, a.begin() + 256 * (g + 1), 0) != sums[g])
                throw std::runtime_error("incorrect A8 sum");
        codes.resize(n * k / 8);
        params.resize(n * (k / 256));
        meta.resize(n);
        grouped.resize(n);
        read(codes.data(), codes.size());
        read(params.data(), params.size());
        read(meta.data(), n);
        read(grouped.data(), n);
        if (f.peek() != std::ifstream::traits_type::eof())
            throw std::runtime_error("trailing input");
        for (auto p : params)
            if (!(p.scale > 0) || !std::isfinite(float(p.scale)) || !std::isfinite(float(p.offset)))
                throw std::runtime_error("invalid FP16 metadata");
    }

    void check_dot(unsigned j, int32_t dot) const {
        unsigned g = j % (k / 256);
        int32_t expected = reference_dot(codes.data() + j * 32, a.data() + g * 256);
        if (dot != expected)
            throw std::runtime_error("INT32 dot mismatch row=" + std::to_string(j / (k / 256)) +
                                     " group=" + std::to_string(g) + " expected=" +
                                     std::to_string(expected) + " actual=" + std::to_string(dot));
    }

    // The scalar oracle reads the eight columns in order, independently of dot4.
    void check_local(unsigned index, int32_t dot) const {
        const auto *x = a.data() + (index % (k / 8)) * 8;
        uint32_t word = codes[index];
        int32_t expected = 0;
        for (unsigned i = 0; i < 8; ++i) {
            int q = (word >> (8 * (i % 4) + 4 * (i / 4))) & 15;
            expected += q * x[i];
        }
        if (dot != expected)
            throw std::runtime_error("local INT32 mismatch at word " + std::to_string(index));
    }

    int32_t emulate_dot(unsigned j, float *row_lanes = nullptr) const {
        int32_t lanes[32];
        const int8_t *x = a.data() + (j % (k / 256)) * 256;
        for (unsigned l = 0; l < 32; ++l) {
            uint32_t pair[2];
            std::memcpy(pair, x + 8 * l, sizeof(pair));
            lanes[l] = lane_dot(codes[j * 32 + l], pair[0], pair[1]);
            if (row_lanes) {
                check_local(j * 32 + l, lanes[l]);
                row_lanes[l] += float(params[j].scale) * lanes[l];
            }
        }
        for (int d = 16; d; d /= 2)
            for (int i = 0; i < d; ++i)
                lanes[i] += lanes[i + d];
        check_dot(j, lanes[0]);
        return lanes[0];
    }

    // Emulate lane ownership and the reduction tree without HIP or a GPU.
    std::vector<float> emulate(Mode mode) const {
        std::vector<float> out(n);
        for (unsigned row = 0; row < n; ++row) {
            float total = 0;
            float row_lanes[32] = {};
            for (unsigned g = 0; g < k / 256; ++g) {
                unsigned j = row * (k / 256) + g;
                float s = params[j].scale, o = params[j].offset;
                if (mode == GroupedRow) {
                    emulate_dot(j, row_lanes);
                    row_lanes[g % 32] += (s * o) * sums[g];
                    continue;
                }
                if (mode == Grouped) {
                    total += (emulate_dot(j) + sums[g] * o) * s;
                    continue;
                }
                float lanes[32] = {};
                float table[16];
                auto round_weight = [&](unsigned q) {
                    uint32_t bits = std::bit_cast<uint32_t>((q + o) * s);
                    bits += 0x7fff + ((bits >> 16) & 1);
                    return std::bit_cast<float>(bits & 0xffff0000u);
                };
                if (mode == Lut)
                    for (unsigned c = 0; c < 16; ++c)
                        table[c] = round_weight(c);
                for (unsigned l = 0; l < 32; ++l) {
                    auto word = codes[j * 32 + l];
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned q = (word >> (8 * (i % 4) + 4 * (i / 4))) & 15;
                        unsigned col = g * 256 + l * 8 + i;
                        float w = mode == Lut ? table[q] : round_weight(q);
                        lanes[l] += w * a[col];
                    }
                }
                for (int d = 16; d; d /= 2)
                    for (int i = 0; i < d; ++i)
                        lanes[i] += lanes[i + d];
                total += lanes[0];
            }
            if (mode == GroupedRow) {
                for (int d = 16; d; d /= 2)
                    for (int i = 0; i < d; ++i)
                        row_lanes[i] += row_lanes[i + d];
                total = row_lanes[0];
            }
            out[row] = total * sx;
        }
        return out;
    }
};
} // namespace muse

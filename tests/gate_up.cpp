#include "bench_input.hpp"
#include "gate_up.hpp"
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
constexpr unsigned kGroupCols = 256;
constexpr unsigned kGroupWords = 32;
constexpr size_t kGuard = 16;
constexpr float kSentinel = -1234567.25f;
constexpr int kScaleMinExp = -2; // scales are 2^-2, 2^-1, 2^0

struct CaseData {
    unsigned groups;
    unsigned pairs;
    int sx_exp;
    float sx;
    std::vector<int8_t> a;
    std::vector<int32_t> sums;
    std::vector<uint32_t> codes;
    std::vector<muse::Params> params;
    std::vector<float> expected;
};

uint64_t next_u64(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Pack 256 unsigned 4-bit codes into 32 nibble-interleaved words independently.
void pack_group(const uint8_t *q, uint32_t *words) {
    for (unsigned l = 0; l < kGroupWords; ++l) {
        uint32_t w = 0;
        for (unsigned b = 0; b < 4; ++b) {
            const uint32_t lo = uint32_t{q[l * 8 + b]} & 15u;
            const uint32_t hi = uint32_t{q[l * 8 + 4 + b]} & 15u;
            w |= (lo | (hi << 4)) << (8 * b);
        }
        words[l] = w;
    }
}

// Compute integer-exact expected outputs directly from packed codes and metadata.
std::vector<float> scalar_expected(const CaseData &c) {
    const size_t rows = size_t{c.pairs} * 2;
    std::vector<float> expected(rows);
    for (size_t r = 0; r < rows; ++r) {
        int64_t row_num = 0;       // units of 2^(kScaleMinExp - 1) = 2^-3
        int64_t row_abs_bound = 0; // guarantees order-independent exact FP32 sum
        for (unsigned g = 0; g < c.groups; ++g) {
            const size_t j = r * c.groups + g;
            const float s = static_cast<float>(c.params[j].scale);
            const float o = static_cast<float>(c.params[j].offset);
            const int64_t s_num = static_cast<int64_t>(std::ldexp(s, -kScaleMinExp));
            const int64_t o_half = static_cast<int64_t>(std::ldexp(o, 1));
            assert(s_num == 1 || s_num == 2 || s_num == 4);
            assert(std::ldexp(static_cast<float>(s_num), kScaleMinExp) == s);
            assert(o_half != 0 && o_half >= -7 && o_half <= 7);
            assert(std::ldexp(static_cast<float>(o_half), -1) == o);

            const uint32_t *words = c.codes.data() + j * kGroupWords;
            const int8_t *x = c.a.data() + size_t{g} * kGroupCols;
            int64_t group_sum_x = 0;
            int64_t group_dot_abs = 0;
            for (unsigned i = 0; i < kGroupCols; ++i) {
                const unsigned shift = (i % 4) * 8 + ((i / 4) % 2) * 4;
                const int64_t q = static_cast<int64_t>((words[i / 8] >> shift) & 15u);
                const int64_t xi = static_cast<int64_t>(x[i]);
                assert(xi >= -127 && xi <= 127);
                const int64_t term = (2 * q + o_half) * s_num * xi;
                row_num += term;
                row_abs_bound += term < 0 ? -term : term;
                group_sum_x += xi;
                group_dot_abs += 2 * q * (xi < 0 ? -xi : xi);
            }
            assert(group_sum_x == c.sums[g]);
            const int64_t group_off_abs =
                (o_half < 0 ? -o_half : o_half) * (group_sum_x < 0 ? -group_sum_x : group_sum_x);
            assert(group_dot_abs + group_off_abs < (1LL << 24));
        }
        assert(row_abs_bound < (1LL << 24));
        const float out = std::ldexp(static_cast<float>(row_num), kScaleMinExp - 1 + c.sx_exp);
        assert(std::isfinite(out));
        assert(std::bit_cast<uint32_t>(out) != std::bit_cast<uint32_t>(kSentinel));
        expected[r] = out;
    }

    // All interleaved gate/up rows must produce distinct outputs.
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = i + 1; j < rows; ++j)
            assert(expected[i] != expected[j]);
    return expected;
}

CaseData make_case(unsigned groups, unsigned pairs, int sx_exp, uint64_t seed) {
    assert(groups >= 2 && pairs >= 1);
    constexpr std::array<int, 3> scale_exps{-2, -1, 0};
    constexpr std::array<int, 8> offsets_half{-7, -5, -3, -1, 1, 3, 5, 7};
    const size_t rows = size_t{pairs} * 2;

    CaseData c;
    c.groups = groups;
    c.pairs = pairs;
    c.sx_exp = sx_exp;
    c.sx = std::ldexp(1.0f, sx_exp);
    c.a.resize(size_t{groups} * kGroupCols);
    c.sums.resize(groups);
    c.codes.resize(rows * groups * kGroupWords);
    c.params.resize(rows * groups);

    uint64_t rng = seed;
    for (unsigned g = 0; g < groups; ++g) {
        int32_t sum = 0;
        for (unsigned i = 0; i < kGroupCols; ++i) {
            // Mixed-sign A8 in [-127, 127], excluding -128.
            int32_t v = static_cast<int32_t>(next_u64(rng) % 255) - 127;
            if (i == 0)
                v = g % 2 == 0 ? 127 : -127;
            else if (i == 1)
                v = g % 2 == 0 ? -63 : 63;
            c.a[size_t{g} * kGroupCols + i] = static_cast<int8_t>(v);
            sum += v;
        }
        c.sums[g] = sum;
    }

    std::array<uint8_t, kGroupCols> q{};
    for (size_t r = 0; r < rows; ++r) {
        for (unsigned g = 0; g < groups; ++g) {
            for (unsigned i = 0; i < kGroupCols; ++i) {
                const uint64_t mix = next_u64(rng) + r * 3 + g * 5 + i;
                q[i] = static_cast<uint8_t>(mix & 15u);
            }
            const size_t j = r * groups + g;
            pack_group(q.data(), c.codes.data() + j * kGroupWords);
            // Keep 4-group absolute bound strictly below 2^24.
            const int s_exp =
                groups >= 4 ? scale_exps[(r + g) % 2] : scale_exps[(r + g) % scale_exps.size()];
            const int o_half =
                groups >= 4 ? (offsets_half[(r * 3 + g) % 6 + 1])
                            : offsets_half[(r * 3 + g) % offsets_half.size()];
            c.params[j] = {static_cast<_Float16>(std::ldexp(1.0f, s_exp)),
                           static_cast<_Float16>(std::ldexp(static_cast<float>(o_half), -1))};
        }
    }

    c.expected = scalar_expected(c);
    return c;
}

template <muse::Mode M> void check_mode(const CaseData &c) {
    const size_t rows = size_t{c.pairs} * 2;
    std::vector<float> buf(kGuard + rows + kGuard, kSentinel);
    float *out = buf.data() + kGuard;

    muse::gate_up_cpu<M>(c.codes.data(), c.params.data(), c.a.data(), c.sums.data(), c.sx,
                         c.groups, c.pairs, out);

    const uint32_t sentinel_bits = std::bit_cast<uint32_t>(kSentinel);
    for (size_t i = 0; i < kGuard; ++i) {
        assert(std::bit_cast<uint32_t>(buf[i]) == sentinel_bits);
        assert(std::bit_cast<uint32_t>(buf[kGuard + rows + i]) == sentinel_bits);
    }
    for (size_t r = 0; r < rows; ++r) {
        assert(std::isfinite(out[r]));
        assert(out[r] == c.expected[r]);
    }
}

void check_all_modes(const CaseData &c) {
    check_mode<muse::Meta>(c);
    check_mode<muse::Lut>(c);
    check_mode<muse::Grouped>(c);
}

// Deterministic case with explicit opposing group sums, nonzero offsets, and interleaved rows.
void test_explicit_pair_order_and_offsets() {
    constexpr unsigned kGroups = 2;
    constexpr unsigned kPairs = 5; // 4-pair tile plus 1 tail pair
    constexpr size_t kRows = size_t{kPairs} * 2;

    CaseData c;
    c.groups = kGroups;
    c.pairs = kPairs;
    c.sx_exp = -2; // 0.25
    c.sx = std::ldexp(1.0f, c.sx_exp);
    c.a.resize(size_t{kGroups} * kGroupCols);
    c.sums.resize(kGroups);
    c.codes.resize(kRows * kGroups * kGroupWords);
    c.params.resize(kRows * kGroups);

    // Group 0 has net positive sum with mixed signs; group 1 has net negative sum.
    int32_t s0 = 0, s1 = 0;
    for (unsigned i = 0; i < kGroupCols; ++i) {
        const int8_t v0 = static_cast<int8_t>(i % 4 == 0 ? -5 : 7);
        const int8_t v1 = static_cast<int8_t>(i % 4 == 0 ? 3 : -9);
        c.a[i] = v0;
        c.a[kGroupCols + i] = v1;
        s0 += v0;
        s1 += v1;
    }
    assert(s0 > 0 && s1 < 0);
    c.sums = {s0, s1};

    std::array<uint8_t, kGroupCols> q{};
    for (size_t r = 0; r < kRows; ++r) {
        for (unsigned g = 0; g < kGroups; ++g) {
            const uint8_t base = static_cast<uint8_t>((r + g * 2) % 16);
            for (unsigned i = 0; i < kGroupCols; ++i)
                q[i] = static_cast<uint8_t>((base + (i % 8)) & 15u);
            const size_t j = r * kGroups + g;
            pack_group(q.data(), c.codes.data() + j * kGroupWords);
            const float scale = (r + g) % 2 == 0 ? 0.5f : 0.25f;
            const float offset = r % 2 == 0 ? -1.5f - 0.5f * static_cast<float>(g)
                                            : 2.5f + 0.5f * static_cast<float>(g);
            c.params[j] = {static_cast<_Float16>(scale), static_cast<_Float16>(offset)};
        }
    }

    c.expected = scalar_expected(c);
    check_all_modes(c);
}

// Halfway between BF16 values. The first tie rounds down, the second up.
void test_rounding_before_accumulation() {
    CaseData c{};
    c.groups = c.pairs = 1;
    c.sx = 1;
    c.a.resize(256);
    c.a[0] = 1;
    c.sums = {1};
    c.codes.resize(64);
    c.params = {{_Float16(1), _Float16(1.00390625f)}, {_Float16(1), _Float16(1.01171875f)}};
    c.expected = {1, 1.015625f};
    check_mode<muse::Meta>(c);
    check_mode<muse::Lut>(c);
    c.expected = {1.00390625f, 1.01171875f};
    check_mode<muse::Grouped>(c);
}

void test_tails_and_groups() {
    constexpr std::array<unsigned, 5> pair_counts{1, 3, 4, 5, 9};
    constexpr std::array<unsigned, 3> group_counts{2, 3, 4};
    constexpr std::array<int, 4> sx_exps{-3, -2, -1, 1};

    uint64_t seed = 0x243f6a8885a308d3ull;
    for (unsigned groups : group_counts) {
        for (size_t idx = 0; idx < pair_counts.size(); ++idx) {
            const unsigned pairs = pair_counts[idx];
            const int sx_exp = sx_exps[(idx + groups) % sx_exps.size()];
            check_all_modes(make_case(groups, pairs, sx_exp, seed));
            seed += 0x1020304050607080ull;
        }
    }
}
} // namespace

int main() {
    test_explicit_pair_order_and_offsets();
    test_tails_and_groups();
    test_rounding_before_accumulation();
}

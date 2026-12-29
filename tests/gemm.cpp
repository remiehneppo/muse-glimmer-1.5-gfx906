#include "dispatch_gemm.hpp"
#include "gemm.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using namespace muse;

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void check_gemm_case(unsigned m, unsigned n, unsigned k, unsigned pad_a, unsigned pad_s,
                     unsigned pad_o) {
    unsigned groups = k / 256;
    unsigned stride_a = k + pad_a;
    unsigned stride_sums = groups + pad_s;
    unsigned stride_out = n + pad_o;

    uint32_t rng = 906u + m * 31u + n * 7u + k;
    std::vector<uint32_t> codes(size_t(n) * (k / 8));
    for (auto &w : codes)
        w = next_u32(rng);

    std::vector<Params> params(size_t(n) * groups);
    for (size_t i = 0; i < params.size(); ++i) {
        float sc = (i % 2 == 0) ? 0.03125f : 0.125f;
        float of = (i % 3 == 0) ? -7.5f : ((i % 3 == 1) ? -8.25f : -6.75f);
        params[i] = Params{_Float16(sc), _Float16(of)};
    }

    // Fill A8 with sentinel -128 in padding slots to ensure padding is never read.
    std::vector<int8_t> a(size_t(m) * stride_a, -128);
    std::vector<int32_t> sums(size_t(m) * stride_sums, 0x7fffffff);
    std::vector<float> sx(m);

    for (unsigned tok = 0; tok < m; ++tok) {
        int8_t *a_row = a.data() + size_t(tok) * stride_a;
        int32_t *s_row = sums.data() + size_t(tok) * stride_sums;
        if (tok % 4 == 0) {
            // Zero row
            std::fill(a_row, a_row + k, int8_t(0));
            sx[tok] = 0x1p-24f;
        } else if (tok % 4 == 1) {
            // Extreme alternating +/-127
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = (i & 1) ? int8_t(127) : int8_t(-127);
            sx[tok] = 4.5f;
        } else if (tok % 4 == 2) {
            // All negative -127
            std::fill(a_row, a_row + k, int8_t(-127));
            sx[tok] = 0.0625f;
        } else {
            // Pseudo-random in [-127, 127]
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = int8_t(int(next_u32(rng) % 255u) - 127);
            sx[tok] = float(_Float16(0.01f * float(1 + (tok % 17))));
        }
        for (unsigned g = 0; g < groups; ++g) {
            int32_t acc = 0;
            for (unsigned i = 0; i < 256; ++i)
                acc += a_row[g * 256 + i];
            s_row[g] = acc;
        }
    }

    const float sentinel = -99999.25f;
    std::vector<float> out(size_t(m) * stride_out, sentinel);
    emulate_gemm(m, n, k, codes.data(), params.data(), a.data(), stride_a, sums.data(),
                 stride_sums, sx.data(), out.data(), stride_out);

    // Verify padding untouched and every token matches M=1 GEMV bit-for-bit.
    for (unsigned tok = 0; tok < m; ++tok) {
        for (unsigned p = n; p < stride_out; ++p)
            assert(out[size_t(tok) * stride_out + p] == sentinel);

        std::vector<float> single(n, sentinel);
        emulate_gemm(1, n, k, codes.data(), params.data(), a.data() + size_t(tok) * stride_a, k,
                     sums.data() + size_t(tok) * stride_sums, groups, sx.data() + tok,
                     single.data(), n);
        for (unsigned row = 0; row < n; ++row) {
            float got = out[size_t(tok) * stride_out + row];
            float exp = single[row];
            assert(std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(exp));
            if (tok % 4 == 0)
                assert(got == 0.0f);
        }
    }
}
// Each GPU repack block copies 32 groups. Check the tile boundary and
// the inverse mapping for both codes and their scale/offset pairs.
template <unsigned Rows> void check_projection_layout() {
    for (unsigned groups : {16u, 26u, 78u}) {
        unsigned per_tile = Rows * groups;
        assert(per_tile % 32 == 0);
        for (unsigned row = 0; row < 2 * Rows; ++row) {
            for (unsigned g = 0; g < groups; ++g) {
                unsigned packed = weight_group<Rows>(row, groups, g);
                assert(packed / per_tile == row / Rows);
                assert(packed % Rows == row % Rows);
                assert(packed / Rows % groups == g);
            }
        }
    }
}
} // namespace

int main() {
    check_projection_layout<kProjectionRows>();
    check_projection_layout<64>();
    check_projection_layout<16>();
    for (unsigned m : {1u, 2u, 4u, 8u, 15u, 16u, 17u}) {
        check_gemm_case(m, 16, 512, 0, 0, 0);
        check_gemm_case(m, 13, 512, 32, 3, 7);
    }
    check_gemm_case(3, 8, 768, 16, 2, 5);

    // find_shape lookups (no dummy m==1 parameter)
    assert(find_shape(8704u, 6656u) && find_shape(8704u, 6656u)->op == "qkvg");
    assert(find_shape(6656u, 4096u) && find_shape(6656u, 4096u)->op == "o");
    assert(find_shape(39936u, 6656u) && find_shape(39936u, 6656u)->op == "gate_up");
    assert(find_shape(6656u, 19968u) && find_shape(6656u, 19968u)->op == "down");
    assert(find_shape(202048u, 6656u) && find_shape(202048u, 6656u)->op == "head");
    assert(find_shape(1024u, 6656u) == nullptr);

    // Verify full coverage and exact kernel schedule for ProjectionPlan (repacked aligned).
    auto check_coverage = [](const ProjectionPlan &p, unsigned m) {
        assert(p.valid && p.count >= 1 && p.count <= p.segments.size());
        unsigned off = 0;
        for (unsigned i = 0; i < p.count; ++i) {
            assert(p.segments[i].row_offset == off);
            assert(p.segments[i].rows > 0);
            off += p.segments[i].rows;
        }
        assert(off == m);
    };

    for (const auto &sh : shapes) {
        const unsigned n = sh.n;
        const unsigned k = sh.k;
        const unsigned groups = k / 256u;
        const bool pf8 = (groups == 16u || (groups == 26u && n >= 39936u));
        const bool two_bar16 = (groups == 26u && n >= 39936u);
        const ProjectionOp op8 = pf8 ? ProjectionOp::SplitGSmallM8_Pf : ProjectionOp::SplitGSmallM8_NoPf;
        const ProjectionOp op16 =
            two_bar16 ? ProjectionOp::SplitGSmallM16_2Bar : ProjectionOp::SplitGSmallM16_1Bar;

        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 17u, 18u, 19u, 32u, 33u, 64u, 65u,
                           81u, 82u, 96u, 97u, 128u}) {
            auto p = plan_projection(m, n, k, kProjectionRows, true);
            check_coverage(p, m);
            for (unsigned i = 0; i < p.count; ++i)
                assert(p.segments[i].weight_first);
            if (m <= 3u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::InterleavedGemv);
            } else if (m == 4u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::SplitGSmallM4_1Bar);
            } else if (m <= 8u) {
                assert(p.count == 1 && p.segments[0].op == op8);
            } else if (m <= 16u) {
                assert(p.count == 1 && p.segments[0].op == op16);
            } else if (m == 17u || m == 18u) {
                assert(p.count == 2);
                assert(p.segments[0].op == ProjectionOp::Prefill16x32 && p.segments[0].rows == 16u);
                assert(p.segments[1].op == ProjectionOp::InterleavedGemv &&
                       p.segments[1].rows == m - 16u);
            } else if (m <= 32u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::Prefill32x64);
            } else if (m <= 63u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::Prefill64x64);
            } else if (m == 64u || m == 128u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::Prefill64x64Full);
            } else if (m == 65u) {
                assert(p.count == 2);
                assert(p.segments[0].op == ProjectionOp::Prefill64x64Full && p.segments[0].rows == 64u);
                assert(p.segments[1].op == ProjectionOp::InterleavedGemv && p.segments[1].rows == 1u);
            } else if (m == 81u || m == 82u) {
                assert(p.count == 3);
                assert(p.segments[0].op == ProjectionOp::Prefill64x64Full && p.segments[0].rows == 64u);
                assert(p.segments[1].op == ProjectionOp::Prefill16x32 && p.segments[1].rows == 16u);
                assert(p.segments[2].op == ProjectionOp::InterleavedGemv &&
                       p.segments[2].rows == m - 80u);
            } else if (m == 96u) {
                assert(p.count == 2);
                assert(p.segments[0].op == ProjectionOp::Prefill64x64Full && p.segments[0].rows == 64u);
                assert(p.segments[1].op == ProjectionOp::Prefill32x64 && p.segments[1].rows == 32u);
            } else if (m == 97u) {
                assert(p.count == 1 && p.segments[0].op == ProjectionOp::Prefill64x64);
            }
        }

        // Unaligned repacked and row-major fallback paths share the exact same fallback table.
        for (bool repacked : {false, true}) {
            const unsigned layout = repacked ? kProjectionRows : 1u;
            const bool aligned = !repacked;
            auto check_fb = [&](unsigned m, ProjectionOp expected) {
                auto p = plan_projection(m, n, k, layout, aligned);
                check_coverage(p, m);
                assert(p.count == 1 && p.segments[0].op == expected && !p.segments[0].weight_first);
            };
            check_fb(1u, ProjectionOp::SmallM2Lds);
            check_fb(2u, ProjectionOp::SmallM2Lds);
            check_fb(3u, ProjectionOp::SmallM4Lds);
            check_fb(4u, ProjectionOp::SmallM4Lds);
            check_fb(8u, n >= 39936u ? ProjectionOp::Prefill8x64 : ProjectionOp::Prefill8x16);
            check_fb(16u, n == 202048u                  ? ProjectionOp::Prefill16x64
                          : (n == 6656u && k == 19968u) ? ProjectionOp::Prefill16x32
                                                        : ProjectionOp::Prefill16x16);
            check_fb(32u, ProjectionOp::Prefill32x64);
            check_fb(64u, ProjectionOp::Prefill64x64);
        }
    }

    // Unknown or invalid shapes fall back cleanly to invalid Ref plan.
    for (auto bad : {plan_projection(1, 1024, 6656), plan_projection(16, 1024, 512),
                     plan_projection(0, 8704, 6656), plan_projection(1, 8704, 100)}) {
        assert(!bad.valid && bad.count == 1 && bad.segments[0].op == ProjectionOp::Ref);
    }

    std::cout << "gemm host tests PASS\n";
    return 0;
}

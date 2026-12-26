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
    for (Mode mode : {Meta, Lut, Grouped}) {
        std::vector<float> out(size_t(m) * stride_out, sentinel);
        emulate_gemm(mode, m, n, k, codes.data(), params.data(), a.data(), stride_a, sums.data(),
                     stride_sums, sx.data(), out.data(), stride_out);

        // Verify padding untouched and every token matches M=1 GEMV bit-for-bit.
        for (unsigned tok = 0; tok < m; ++tok) {
            for (unsigned p = n; p < stride_out; ++p)
                assert(out[size_t(tok) * stride_out + p] == sentinel);

            std::vector<float> single(n, sentinel);
            emulate_gemm(mode, 1, n, k, codes.data(), params.data(), a.data() + size_t(tok) * stride_a,
                         k, sums.data() + size_t(tok) * stride_sums, groups, sx.data() + tok,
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

    // Meta and Lut must match bit-for-bit across all tokens.
    std::vector<float> out_meta(size_t(m) * stride_out, sentinel);
    std::vector<float> out_lut(size_t(m) * stride_out, sentinel);
    emulate_gemm(Meta, m, n, k, codes.data(), params.data(), a.data(), stride_a, sums.data(),
                 stride_sums, sx.data(), out_meta.data(), stride_out);
    emulate_gemm(Lut, m, n, k, codes.data(), params.data(), a.data(), stride_a, sums.data(),
                 stride_sums, sx.data(), out_lut.data(), stride_out);
    assert(out_meta == out_lut);
}
} // namespace

int main() {
    for (unsigned m : {1u, 2u, 4u, 8u, 15u, 16u, 17u}) {
        check_gemm_case(m, 16, 512, 0, 0, 0);
        check_gemm_case(m, 13, 512, 32, 3, 7);
    }
    check_gemm_case(3, 8, 768, 16, 2, 5);

    // Dispatch threshold & fallback tests (P2c-04)
    for (unsigned n : {8704u, 6656u, 39936u, 202048u}) {
        unsigned k = (n == 6656u) ? 4096u : 6656u;
        assert(select_gemm_kernel(Mode::Grouped, 1, n, k) == GemmKernel::GemvTuned);
        assert(select_gemm_kernel(Mode::Grouped, 2, n, k) == GemmKernel::SmallM2Lds);
        assert(select_gemm_kernel(Mode::Grouped, 3, n, k) == GemmKernel::SmallM4Lds);
        assert(select_gemm_kernel(Mode::Grouped, 4, n, k) == GemmKernel::SmallM4Lds);
        assert(select_gemm_kernel(Mode::Grouped, 5, n, k) ==
               ((n >= 39936u) ? GemmKernel::Prefill8x64 : GemmKernel::Prefill8x16));
        assert(select_gemm_kernel(Mode::Grouped, 8, n, k) ==
               ((n >= 39936u) ? GemmKernel::Prefill8x64 : GemmKernel::Prefill8x16));
        assert(select_gemm_kernel(Mode::Grouped, 12, n, k) ==
               ((n == 202048u) ? GemmKernel::Prefill16x64 : GemmKernel::Prefill16x16));
        assert(select_gemm_kernel(Mode::Grouped, 16, n, k) ==
               ((n == 202048u) ? GemmKernel::Prefill16x64 : GemmKernel::Prefill16x16));
        assert(select_gemm_kernel(Mode::Grouped, 17, n, k) == GemmKernel::Prefill32x64);
        assert(select_gemm_kernel(Mode::Grouped, 32, n, k) == GemmKernel::Prefill32x64);
        assert(select_gemm_kernel(Mode::Grouped, 33, n, k) == GemmKernel::Prefill64x64);
        assert(select_gemm_kernel(Mode::Grouped, 64, n, k) == GemmKernel::Prefill64x64);
        assert(select_gemm_kernel(Mode::Grouped, 128, n, k) == GemmKernel::Prefill64x64);
    }
    assert(select_gemm_kernel(Mode::Grouped, 1, 6656, 19968) == GemmKernel::GemvTuned);
    assert(select_gemm_kernel(Mode::Grouped, 8, 6656, 19968) == GemmKernel::Prefill8x16);
    assert(select_gemm_kernel(Mode::Grouped, 16, 6656, 19968) == GemmKernel::Prefill16x32);
    assert(select_gemm_kernel(Mode::Grouped, 64, 6656, 19968) == GemmKernel::Prefill64x64);

    // Non-grouped modes use SmallM across all M >= 5 (no gemm_ref fallback for M > 16)
    assert(select_gemm_kernel(Mode::Lut, 1, 8704, 6656) == GemmKernel::GemvTuned);
    assert(select_gemm_kernel(Mode::Lut, 8, 8704, 6656) == GemmKernel::SmallM8Lds);
    assert(select_gemm_kernel(Mode::Lut, 16, 8704, 6656) == GemmKernel::SmallM8Lds);
    assert(select_gemm_kernel(Mode::Lut, 21, 8704, 6656) == GemmKernel::SmallM8Lds);
    assert(select_gemm_kernel(Mode::Lut, 64, 8704, 6656) == GemmKernel::SmallM8Lds);
    assert(select_gemm_kernel(Mode::Meta, 32, 8704, 6656) == GemmKernel::SmallM8Lds);

    // Unknown or invalid shapes fall back cleanly to Ref
    assert(select_gemm_kernel(Mode::Grouped, 1, 1024, 6656) == GemmKernel::Ref);
    assert(select_gemm_kernel(Mode::Grouped, 16, 1024, 512) == GemmKernel::Ref);
    assert(select_gemm_kernel(Mode::Grouped, 0, 8704, 6656) == GemmKernel::Ref);
    assert(select_gemm_kernel(Mode::Grouped, 1, 8704, 100) == GemmKernel::Ref);

    std::cout << "gemm host tests PASS\n";
    return 0;
}

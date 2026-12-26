#include "kv_q4_kernels.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace muse;
}

int main() {
    static_assert(sizeof(KvQ4Group) == 20);
    static_assert(kKvQ4BytesPerTokenKV == 160);

    // 1. Constant, zero, negative, outlier, 2^-24 min scale, and RTNE boundary checks
    {
        float zeros[32]{};
        KvQ4Group g{};
        kv_q4_quantize_group(zeros, g);
        float out[32]{};
        kv_q4_dequantize_group(g, out);
        assert(g.scale_bits == host_f32_to_f16_rtne(kKvQ4MinScale));
        for (float v : out)
            assert(v == 0.0f);
    }
    {
        float neg[32];
        for (int i = 0; i < 32; ++i)
            neg[i] = -2.0f;
        KvQ4Group g{};
        kv_q4_quantize_group(neg, g);
        float out[32]{};
        kv_q4_dequantize_group(g, out);
        for (float v : out)
            assert(std::fabs(v - (-2.0f)) < 1e-2f);
    }
    {
        float edge[32]{};
        edge[0] = 0.0f;
        edge[1] = 0.5f;
        edge[2] = 1.5f;
        edge[3] = 2.5f;
        edge[4] = 15.0f; // scale = 1.0, offset = 0 -> RTNE ties at 0.5->0, 1.5->2, 2.5->2
        KvQ4Group g{};
        kv_q4_quantize_group(edge, g);
        assert((g.codes[0] & 0xFu) == 0u);
        assert(((g.codes[0] >> 4) & 0xFu) == 0u);
        assert(((g.codes[0] >> 8) & 0xFu) == 2u);
        assert(((g.codes[0] >> 12) & 0xFu) == 2u);
        assert(((g.codes[0] >> 16) & 0xFu) == 15u);
    }
    {
        // Random distribution check (relative L2 around ~0.07-0.09)
        std::mt19937 rng(906);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        double sq_err = 0.0, sq_ref = 0.0;
        for (int grp = 0; grp < 64; ++grp) {
            float in[32], rec[32];
            for (int i = 0; i < 32; ++i)
                in[i] = dist(rng);
            KvQ4Group g{};
            kv_q4_quantize_group(in, g);
            kv_q4_dequantize_group(g, rec);
            for (int i = 0; i < 32; ++i) {
                double d = double(rec[i]) - double(in[i]);
                sq_err += d * d;
                sq_ref += double(in[i]) * double(in[i]);
            }
        }
        double rel_l2 = std::sqrt(sq_err / sq_ref);
        assert(rel_l2 < 0.12);
    }

    std::cout << "kv_q4 host tests PASS\n";
    return 0;
}

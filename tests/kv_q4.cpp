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

    // Near-constant high-magnitude vectors must not overflow FP16 offset_bits to +/-Inf.
    for (std::pair<float, float> pair :
         std::vector<std::pair<float, float>>{{100.0f, 100.001f}, {1.0f, 1.0002f}, {-100.0f, -99.999f}}) {
        float hc[32];
        for (int i = 0; i < 32; ++i)
            hc[i] = (i % 2 == 0) ? pair.first : pair.second;
        KvQ4Group g{};
        kv_q4_quantize_group(hc, g);
        assert(std::isfinite(host_f16_to_f32(g.scale_bits)));
        assert(std::isfinite(host_f16_to_f32(g.offset_bits)));
        float rec[32]{};
        kv_q4_dequantize_group(g, rec);
        for (float v : rec)
            assert(std::isfinite(v));
    }

    // NaN / +/-Inf inputs must yield finite metadata and valid codes.
    {
        float bad[32]{};
        bad[0] = std::numeric_limits<float>::quiet_NaN();
        bad[1] = std::numeric_limits<float>::infinity();
        bad[2] = -std::numeric_limits<float>::infinity();
        KvQ4Group g{};
        kv_q4_quantize_group(bad, g);
        assert(std::isfinite(host_f16_to_f32(g.scale_bits)));
        assert(std::isfinite(host_f16_to_f32(g.offset_bits)));
    }

    // NaN at index 0 vs index > 0: both yield finite metadata/codes and identical
    // quantization of the remaining finite values (NaN slot quantizes to code 0).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        float a[32], b[32];
        for (int i = 0; i < 32; ++i) { a[i] = b[i] = 2.0f; }
        a[1] = b[1] = 1.0f; a[2] = b[2] = 4.0f;
        a[0] = nan; b[7] = nan;
        KvQ4Group ga{}, gb{};
        kv_q4_quantize_group(a, ga);
        kv_q4_quantize_group(b, gb);
        assert(ga.scale_bits == gb.scale_bits && ga.offset_bits == gb.offset_bits);
        float ra[32]{}, rb[32]{};
        kv_q4_dequantize_group(ga, ra); kv_q4_dequantize_group(gb, rb);
        for (int i = 0; i < 32; ++i) { assert(std::isfinite(ra[i])); assert(std::isfinite(rb[i])); }
        assert(ra[0] == rb[7]);
        for (int i = 0; i < 32; ++i) if (i != 0 && i != 7) assert(ra[i] == rb[i]);
    }

    // Extreme lo (+/-1e10) must yield finite scale/offset and dequantized values.
    for (float lo_val : {1e10f, -1e10f}) {
        float extreme[32];
        for (int i = 0; i < 32; ++i) extreme[i] = lo_val;
        KvQ4Group g{};
        kv_q4_quantize_group(extreme, g);
        assert(std::isfinite(host_f16_to_f32(g.scale_bits)));
        assert(std::isfinite(host_f16_to_f32(g.offset_bits)));
        float rec[32]{};
        kv_q4_dequantize_group(g, rec);
        for (float v : rec) assert(std::isfinite(v));
    }

    std::cout << "kv_q4 host tests PASS\n";
    return 0;
}

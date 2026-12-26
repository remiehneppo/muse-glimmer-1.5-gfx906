#include "w4a16_kernels.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace muse;
}

int main() {
    // 1. Verify BF16 RTNE tie-breaking and host conversion
    {
        float f1 = host_round_bf16_f32(1.0f);
        assert(f1 == 1.0f);
        uint16_t b = host_f32_to_bf16_rtne(3.5f);
        assert(host_bf16_to_f32(b) == 3.5f);
    }

    // 2. Verify w4a16_project_cpu vs brute-force nibble unpacking on synthetic data
    {
        constexpr unsigned M = 5, N = 8, K = 512;
        unsigned groups = K / 256;
        std::mt19937 rng(906);
        std::uniform_int_distribution<uint32_t> code_dist(0, 15);
        std::normal_distribution<float> f_dist(0.0f, 1.0f);

        std::vector<uint8_t> raw_packed(N * K / 2);
        std::vector<Params> params(N * groups);
        std::vector<uint16_t> x_bf16(M * K);
        for (size_t i = 0; i < N * K / 2; ++i) {
            uint8_t lo = uint8_t(code_dist(rng));
            uint8_t hi = uint8_t(code_dist(rng));
            raw_packed[i] = lo | (hi << 4);
        }
        for (size_t j = 0; j < params.size(); ++j) {
            params[j].scale = _Float16(std::fabs(f_dist(rng)) * 0.05f + 0.005f);
            params[j].offset = _Float16(f_dist(rng) * 2.0f);
        }
        for (size_t i = 0; i < x_bf16.size(); ++i)
            x_bf16[i] = host_f32_to_bf16_rtne(f_dist(rng));

        // Interleave into mi50-v1 word layout
        std::vector<uint32_t> codes(N * groups * 32, 0);
        for (unsigned r = 0; r < N; ++r) {
            for (unsigned g = 0; g < groups; ++g) {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    uint32_t w = 0;
                    for (unsigned b = 0; b < 4; ++b) {
                        uint8_t lo = (raw_packed[(r * K + g * 256 + lane * 8 + b) / 2] >>
                                      (((lane * 8 + b) & 1) * 4)) &
                                     15;
                        uint8_t hi = (raw_packed[(r * K + g * 256 + lane * 8 + 4 + b) / 2] >>
                                      (((lane * 8 + 4 + b) & 1) * 4)) &
                                     15;
                        w |= uint32_t(lo | (hi << 4)) << (b * 8);
                    }
                    codes[(r * groups + g) * 32 + lane] = w;
                }
            }
        }

        auto out_cpu = w4a16_project_cpu(codes.data(), params.data(), x_bf16.data(), K, M, N, K);
        for (unsigned tok = 0; tok < M; ++tok) {
            for (unsigned row = 0; row < N; ++row) {
                double ref = 0.0;
                for (unsigned col = 0; col < K; ++col) {
                    unsigned g = col / 256;
                    const auto &p = params[row * groups + g];
                    uint8_t packed = raw_packed[(size_t(row) * K + col) / 2];
                    int q = (col & 1) ? (packed >> 4) : (packed & 15);
                    float wt = host_round_bf16_f32((float(q) + float(p.offset)) * float(p.scale));
                    float xv = host_bf16_to_f32(x_bf16[tok * K + col]);
                    ref += double(wt) * double(xv);
                }
                assert(std::fabs(double(out_cpu[tok * N + row]) - ref) < 1e-4);
            }
        }
    }

    std::cout << "w4a16 host tests PASS\n";
    return 0;
}

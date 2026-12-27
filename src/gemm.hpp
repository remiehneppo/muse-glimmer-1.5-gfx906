#pragma once
#include "bench_input.hpp"
#include "group_dot.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace muse {

// On disk, each row owns consecutive 256-element groups. In VRAM a wave
// reading the same group of eight adjacent rows should fetch adjacent bytes.
constexpr unsigned kProjectionRows = 128;
template <unsigned Rows>
#ifdef __HIPCC__
__host__ __device__
#endif
    constexpr unsigned weight_group(unsigned row, unsigned groups, unsigned g) {
    return row / Rows * (Rows * groups) + g * Rows + row % Rows;
}

// CPU reference for multi-token Grouped W4A8 projection with arbitrary M and strides.
// A8 is [M, stride_a] (first K columns valid per row), sums is [M, stride_sums]
// (first K/256 valid), sx is [M], and out is [M, stride_out] (first N written).
inline void emulate_gemm(unsigned m, unsigned n, unsigned k, const uint32_t *codes,
                         const Params *params, const int8_t *a, unsigned stride_a,
                         const int32_t *sums, unsigned stride_sums, const float *sx, float *out,
                         unsigned stride_out) {
    if (k == 0 || (k % 256) != 0)
        throw std::invalid_argument("k must be a positive multiple of 256");
    if (stride_a < k || stride_sums < k / 256 || stride_out < n)
        throw std::invalid_argument("stride smaller than logical dimension");
    unsigned groups = k / 256;
    for (unsigned tok = 0; tok < m; ++tok) {
        const int8_t *a_row = a + size_t(tok) * stride_a;
        const int32_t *s_row = sums + size_t(tok) * stride_sums;
        float *o_row = out + size_t(tok) * stride_out;
        float scale_x = sx[tok];
        for (unsigned row = 0; row < n; ++row) {
            float total = 0;
            for (unsigned g = 0; g < groups; ++g) {
                unsigned j = row * groups + g;
                float s = float(params[j].scale), o = float(params[j].offset);
                int32_t lanes[32];
                const int8_t *x = a_row + g * 256;
                for (unsigned l = 0; l < 32; ++l) {
                    uint32_t pair[2];
                    std::memcpy(pair, x + 8 * l, sizeof(pair));
                    lanes[l] = lane_dot(codes[j * 32 + l], pair[0], pair[1]);
                }
                for (int d = 16; d; d /= 2)
                    for (int i = 0; i < d; ++i)
                        lanes[i] += lanes[i + d];
                total += (lanes[0] + s_row[g] * o) * s;
            }
            o_row[row] = total * scale_x;
        }
    }
}

#ifdef __HIPCC__

// Reference multi-token Grouped kernel: 1D-equivalent GEMV over (row, tok) with stride support.
// Block = 128 threads (4 rows x 32 lanes). Grid = (ceil(N/4), M).
__global__ void gemm_ref(const uint32_t *codes, const Params *params, const uint32_t *a,
                         unsigned stride_a_words, const int32_t *sums, unsigned stride_sums,
                         const float *sx, unsigned m, unsigned n, unsigned groups, float *out,
                         unsigned stride_out) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32;
    unsigned row = blockIdx.x * 4 + slot;
    unsigned tok = blockIdx.y;
    if (tok >= m)
        return;
    const uint32_t *a_tok = a + size_t(tok) * stride_a_words;
    const int32_t *s_tok = sums + size_t(tok) * stride_sums;
    float total = 0;
    for (unsigned g = 0; g < groups; ++g) {
        bool valid_row = row < n;
        unsigned j = valid_row ? (row * groups + g) : 0;
        float s = valid_row ? float(params[j].scale) : 0.0f;
        float o = valid_row ? float(params[j].offset) : 0.0f;
        uint32_t w = valid_row ? codes[j * 32 + lane] : 0u;
        unsigned base = g * 64 + lane * 2;
        int dot = valid_row ? lane_dot(w, a_tok[base], a_tok[base + 1]) : 0;
        for (int d = 16; d; d /= 2)
            dot += __shfl_down(dot, d, 32);
        if (!lane && valid_row)
            total += (dot + s_tok[g] * o) * s;
    }
    if (!lane && row < n)
        out[size_t(tok) * stride_out + row] = total * sx[tok];
}

// Small-M weight-tile reuse kernel (TileM in {2, 4, 8, 16}).
// Block = 128 threads (4 rows x 32 lanes). Grid = (ceil(N/4), ceil(M/TileM)).
// Loads each W4 weight word and FP16 Params once and reuses across up to TileM tokens.
// Strictly guards tok < m so odd M (e.g. M=15) never reads padding rows.
template <unsigned TileM, bool UseLds, unsigned Rows = 1>
__global__ void small_m_gemm(const uint32_t *codes, const Params *params, const uint32_t *a,
                             unsigned stride_a_words, const int32_t *sums, unsigned stride_sums,
                             const float *sx, unsigned m, unsigned n, unsigned groups, float *out,
                             unsigned stride_out) {
    unsigned lane = threadIdx.x % 32, slot = threadIdx.x / 32;
    unsigned row = blockIdx.x * 4 + slot;
    unsigned tok_base = blockIdx.y * TileM;
    if (tok_base >= m)
        return;
    unsigned active_m = (m - tok_base) < TileM ? (m - tok_base) : TileM;
    bool valid_row = row < n;

    __shared__ uint32_t a_lds[UseLds ? TileM : 1][64];

    float total[TileM];
#pragma unroll
    for (unsigned t = 0; t < TileM; ++t)
        total[t] = 0.0f;

    for (unsigned g = 0; g < groups; ++g) {
        if constexpr (UseLds) {
            // 128 threads cooperatively load active_m * 64 uint32 words of group g.
            unsigned total_words = active_m * 64;
            for (unsigned idx = threadIdx.x; idx < total_words; idx += 128) {
                unsigned t = idx / 64;
                unsigned w_off = idx % 64;
                a_lds[t][w_off] = a[size_t(tok_base + t) * stride_a_words + g * 64 + w_off];
            }
            __syncthreads();
        }

        unsigned j = valid_row ? weight_group<Rows>(row, groups, g) : 0;
        float s = valid_row ? float(params[j].scale) : 0.0f;
        float o = valid_row ? float(params[j].offset) : 0.0f;
        uint32_t w = valid_row ? codes[j * 32 + lane] : 0u;
        unsigned base = g * 64 + lane * 2;

#pragma unroll
        for (unsigned t = 0; t < TileM; ++t) {
            int dot = 0;
            if (t < active_m && valid_row) {
                uint32_t a0 = UseLds ? a_lds[t][lane * 2]
                                     : a[size_t(tok_base + t) * stride_a_words + base];
                uint32_t a1 = UseLds ? a_lds[t][lane * 2 + 1]
                                     : a[size_t(tok_base + t) * stride_a_words + base + 1];
                dot = lane_dot(w, a0, a1);
            }
            for (int d = 16; d; d /= 2)
                dot += __shfl_down(dot, d, 32);
            if (!lane && t < active_m && valid_row) {
                int32_t sum_g = sums[size_t(tok_base + t) * stride_sums + g];
                total[t] += (dot + sum_g * o) * s;
            }
        }

        if constexpr (UseLds)
            __syncthreads();
    }

    if (!lane && valid_row) {
        for (unsigned t = 0; t < active_m; ++t)
            out[size_t(tok_base + t) * stride_out + row] = total[t] * sx[tok_base + t];
    }
}

// 2D-tiled double-buffered prefill GEMM for Grouped W4A8 with K-group 256 pipeline.
// Uses K_STEP = 64 columns (4 sub-steps per 256-group), 128-bit uint4 global loads,
// transposed 16-byte-aligned LDS with ds_read_b128, and software-pipelined sub-steps.
// Matches gemm_ref bit-for-bit with zero cross-lane shuffles.
template <unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN, unsigned Rows = 1,
          bool Aligned = false, bool FullM = false, bool WeightFirst = false>
__global__ __launch_bounds__((TileM / RegM) * (TileN / RegN),
                             2) void gemm_prefill(const uint32_t *codes, const Params *params,
                                                  const uint32_t *a, unsigned stride_a_words,
                                                  const int32_t *sums, unsigned stride_sums,
                                                  const float *sx, unsigned m, unsigned n,
                                                  unsigned groups, float *out, unsigned stride_out) {
    constexpr unsigned ThreadsM = TileM / RegM;
    constexpr unsigned ThreadsN = TileN / RegN;
    constexpr unsigned BlockThreads = ThreadsM * ThreadsN;
    static_assert(TileM % RegM == 0 && TileN % RegN == 0);
    static_assert(RegM == 1 || RegM == 2 || RegM == 4 || RegM == 8);
    static_assert(RegN == 2 || RegN == 4 || RegN == 8);
    static_assert(BlockThreads == 64 || BlockThreads == 128 || BlockThreads == 256);

    unsigned tid = threadIdx.x;
    unsigned tm = tid / ThreadsN;
    unsigned tn = tid % ThreadsN;
    // On full tiles, adjacent workgroups can consume the same weight panel.
    unsigned m_base = (WeightFirst ? blockIdx.x : blockIdx.y) * TileM;
    unsigned n_base = (WeightFirst ? blockIdx.y : blockIdx.x) * TileN;
    if (m_base >= m || n_base >= n)
        return;

    // Unpadded 64x64 fits both buffers in 16 KiB. The 32x64 tile
    // and the general path run faster with four words of padding.
    constexpr unsigned padding = Aligned && TileM != 32 ? 0 : 4;
    constexpr unsigned kASt = TileM + padding;
    constexpr unsigned kWSt = TileN + padding;
    __shared__ uint32_t a_lds[2][16][kASt];
    __shared__ uint32_t w_lds[2][16][kWSt];

    // Aligned projections have complete N tiles and uint4-aligned A rows.
    // Reuse the last valid input for unused rows of the final M tile so
    // the inner loops stay uniform. Only real rows may read sx and store.
    static_assert(!FullM || Aligned);
    auto input_row = [=](unsigned row) { return Aligned && !FullM ? min(row, m - 1) : row; };
    constexpr int kUnroll = !Aligned ? 2 : TileM == 64 ? 16 : 4;
    const bool a_vec_aligned =
        (stride_a_words % 4) == 0 && reinterpret_cast<uintptr_t>(a) % alignof(uint4) == 0;

    auto load_sub = [&](unsigned buf, unsigned g, unsigned sub) {
        // Load A8: TileM * 4 uint4 chunks (16 uint32 per token in K_STEP=64).
        for (unsigned idx = tid; idx < TileM * 4; idx += BlockThreads) {
            unsigned lm = idx / 4;
            unsigned c4 = idx % 4;
            unsigned gm = input_row(m_base + lm);
            uint4 av{0u, 0u, 0u, 0u};
            if (Aligned || gm < m) {
                size_t off = size_t(gm) * stride_a_words + size_t(g) * 64 + sub * 16 + c4 * 4;
                if (Aligned || a_vec_aligned) {
                    av = *reinterpret_cast<const uint4 *>(a + off);
                } else {
                    av.x = a[off];
                    av.y = a[off + 1];
                    av.z = a[off + 2];
                    av.w = a[off + 3];
                }
            }
            a_lds[buf][c4 * 4 + 0][lm] = av.x;
            a_lds[buf][c4 * 4 + 1][lm] = av.y;
            a_lds[buf][c4 * 4 + 2][lm] = av.z;
            a_lds[buf][c4 * 4 + 3][lm] = av.w;
        }
        // Load W4: TileN * 2 uint4 chunks (8 packed uint32 = 16 dot4 words per row).
        for (unsigned idx = tid; idx < TileN * 2; idx += BlockThreads) {
            unsigned ln = idx / 2;
            unsigned c4 = idx % 2;
            unsigned gn = n_base + ln;
            uint4 wv{0u, 0u, 0u, 0u};
            if (Aligned || gn < n) {
                size_t off = weight_group<Rows>(gn, groups, g) * 32 + sub * 8 + c4 * 4;
                wv = *reinterpret_cast<const uint4 *>(codes + off);
            }
            unsigned kbase = c4 * 8;
            w_lds[buf][kbase + 0][ln] = wv.x & 0x0f0f0f0fu;
            w_lds[buf][kbase + 1][ln] = (wv.x >> 4) & 0x0f0f0f0fu;
            w_lds[buf][kbase + 2][ln] = wv.y & 0x0f0f0f0fu;
            w_lds[buf][kbase + 3][ln] = (wv.y >> 4) & 0x0f0f0f0fu;
            w_lds[buf][kbase + 4][ln] = wv.z & 0x0f0f0f0fu;
            w_lds[buf][kbase + 5][ln] = (wv.z >> 4) & 0x0f0f0f0fu;
            w_lds[buf][kbase + 6][ln] = wv.w & 0x0f0f0f0fu;
            w_lds[buf][kbase + 7][ln] = (wv.w >> 4) & 0x0f0f0f0fu;
        }
    };

    float acc[RegM][RegN];
#pragma unroll
    for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
        for (unsigned rn = 0; rn < RegN; ++rn)
            acc[rm][rn] = 0.0f;

    for (unsigned g = 0; g < groups; ++g) {
        int32_t dot[RegM][RegN];
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn)
                dot[rm][rn] = 0;

        load_sub(0, g, 0);
        __syncthreads();

        for (unsigned sub = 0; sub < 4; ++sub) {
            unsigned buf = sub & 1u;
            if (sub < 3)
                load_sub(buf ^ 1u, g, sub + 1);

#pragma clang loop unroll_count(kUnroll)
            for (unsigned ks = 0; ks < 16; ++ks) {
                uint32_t av[RegM], wv[RegN];
                if constexpr (RegM == 1) {
                    av[0] = a_lds[buf][ks][tm];
                } else if constexpr (RegM == 2) {
                    uint2 v2 = *reinterpret_cast<const uint2 *>(&a_lds[buf][ks][tm * 2]);
                    av[0] = v2.x;
                    av[1] = v2.y;
                } else {
#pragma unroll
                    for (unsigned rm = 0; rm < RegM; rm += 4) {
                        uint4 v4 = *reinterpret_cast<const uint4 *>(&a_lds[buf][ks][tm * RegM + rm]);
                        av[rm + 0] = v4.x;
                        av[rm + 1] = v4.y;
                        av[rm + 2] = v4.z;
                        av[rm + 3] = v4.w;
                    }
                }
                if constexpr (RegN == 2) {
                    uint2 v2 = *reinterpret_cast<const uint2 *>(&w_lds[buf][ks][tn * 2]);
                    wv[0] = v2.x;
                    wv[1] = v2.y;
                } else {
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; rn += 4) {
                        uint4 v4 = *reinterpret_cast<const uint4 *>(&w_lds[buf][ks][tn * RegN + rn]);
                        wv[rn + 0] = v4.x;
                        wv[rn + 1] = v4.y;
                        wv[rn + 2] = v4.z;
                        wv[rn + 3] = v4.w;
                    }
                }
#pragma unroll
                for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; ++rn)
                        dot[rm][rn] = __builtin_amdgcn_sdot4(wv[rn], av[rm], dot[rm][rn], false);
            }
            // Substep 3 reads buffer 1. The barrier after substep 2 has
            // retired all reads of buffer 0, so the next group can fill it
            // immediately. Its initial barrier protects reuse of buffer 1.
            if (!WeightFirst || sub != 3)
                __syncthreads();
        }

        // Apply group offset and scale in exact Grouped FP32 order.
        float s_val[RegN], o_val[RegN];
#pragma unroll
        for (unsigned rn = 0; rn < RegN; ++rn) {
            unsigned gn = n_base + tn * RegN + rn;
            if (Aligned || gn < n) {
                Params p = params[weight_group<Rows>(gn, groups, g)];
                s_val[rn] = float(p.scale);
                o_val[rn] = float(p.offset);
            } else {
                s_val[rn] = 0.0f;
                o_val[rn] = 0.0f;
            }
        }
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm) {
            unsigned gm = input_row(m_base + tm * RegM + rm);
            int32_t sum_g = (Aligned || gm < m) ? sums[size_t(gm) * stride_sums + g] : 0;
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn)
                acc[rm][rn] += (dot[rm][rn] + sum_g * o_val[rn]) * s_val[rn];
        }
    }

#pragma unroll
    for (unsigned rm = 0; rm < RegM; ++rm) {
        unsigned gm = m_base + tm * RegM + rm;
        if (FullM || gm < m) {
            float scale_x = sx[gm];
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn) {
                unsigned gn = n_base + tn * RegN + rn;
                if (Aligned || gn < n)
                    out[size_t(gm) * stride_out + gn] = acc[rm][rn] * scale_x;
            }
        }
    }
}

#endif // __HIPCC__

} // namespace muse

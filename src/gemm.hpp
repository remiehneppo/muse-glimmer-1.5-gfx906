#pragma once
#include "swiglu_a8.hpp"
#include "w4_layout.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace muse {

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
        size_t j = valid_row ? (size_t(row) * groups + g) : 0;
        float s = valid_row ? float(params[j].scale) : 0.0f;
        float o = valid_row ? float(params[j].offset) : 0.0f;
        uint32_t w = valid_row ? codes[j * 32u + lane] : 0u;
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

        size_t j = valid_row ? weight_group<Rows>(row, groups, g) : 0;
        float s = valid_row ? float(params[j].scale) : 0.0f;
        float o = valid_row ? float(params[j].offset) : 0.0f;
        uint32_t w = valid_row ? codes[j * 32u + lane] : 0u;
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
          bool Aligned = false, bool FullM = false, bool WeightFirst = false,
          bool EarlyMetadata = false, bool ShareSums = false, bool FuseGateUp = false,
          bool NextGroup = false, unsigned MinBlocks = 3>
__global__ __launch_bounds__((TileM / RegM) * (TileN / RegN),
                             (Aligned && FullM && WeightFirst && TileM == 64 && TileN == 64 &&
                              RegM == 4 && RegN == 4 && Rows == kProjectionRows)
                                 ? MinBlocks
                                 : 2)
void gemm_prefill(const uint32_t *__restrict__ codes, const Params *__restrict__ params,
                  const uint32_t *__restrict__ a, unsigned stride_a_words,
                  const int32_t *__restrict__ sums, unsigned stride_sums,
                  const float *__restrict__ sx, unsigned m, unsigned n, unsigned groups,
                  float *__restrict__ out, unsigned stride_out) {
    constexpr unsigned ThreadsM = TileM / RegM;
    constexpr unsigned ThreadsN = TileN / RegN;
    constexpr unsigned BlockThreads = ThreadsM * ThreadsN;
    static_assert(TileM % RegM == 0 && TileN % RegN == 0);
    static_assert(RegM == 1 || RegM == 2 || RegM == 4 || RegM == 8);
    static_assert(RegN == 2 || RegN == 4 || RegN == 8);
    static_assert(BlockThreads == 64 || BlockThreads == 128 || BlockThreads == 256);

    constexpr bool kFastSwiz64 = Aligned && FullM && WeightFirst && TileM == 64 && TileN == 64 &&
                                 RegM == 4 && RegN == 4 && Rows == kProjectionRows;
    static_assert(!FuseGateUp || kFastSwiz64);
    if constexpr (kFastSwiz64) {
        // Bank-conflict-free XOR-swizzled 64x64 W4A8 kernel (16 KiB LDS, 84 VGPR, 12 waves/CU).
        // Grouping K into 4x4 (c_grp, j) enables ds_write2st64_b32 (half the LDS stores),
        // uint2 W4 keeps all 256 threads active, hoisted pointers eliminate per-substep 64-bit
        // address math, and split A/W prefetch (after cg=0 / cg=1) hides global latency.
        static_assert(Rows % RegN == 0);
        constexpr unsigned kWGroupStep = 32u * Rows;
        constexpr unsigned kAGroupStep = 64u;

        unsigned tid = threadIdx.x;
        unsigned tm = tid / ThreadsN;
        unsigned tn = tid % ThreadsN;
        unsigned m_base = blockIdx.x * TileM;
        unsigned n_base = blockIdx.y * TileN;
        if (m_base >= m || n_base >= n)
            return;

        __shared__ uint32_t a_lds[2][4][4][64];
        __shared__ uint32_t w_lds[2][4][4][64];

        unsigned lm = tid / 4u;
        unsigned c = tid % 4u;
        const uint32_t *a_ptr = a + size_t(m_base + lm) * stride_a_words + c * 4u;
        const uint32_t *w_ptr =
            codes + size_t(weight_group<Rows>(n_base + lm, groups, 0)) * 32u + c * 2u;
        const Params *p_ptr = params + weight_group<Rows>(n_base + tn * 4u, groups, 0);
        const int32_t *s_ptr = sums + size_t(m_base + tm * 4u) * stride_sums;
        unsigned r_w_swiz = lm ^ (c << 3);

        auto load_a = [&](unsigned buf, unsigned sub_a_off) {
            uint4 av = *reinterpret_cast<const uint4 *>(a_ptr + sub_a_off);
            a_lds[buf][c][0][r_w_swiz] = av.x;
            a_lds[buf][c][1][r_w_swiz] = av.y;
            a_lds[buf][c][2][r_w_swiz] = av.z;
            a_lds[buf][c][3][r_w_swiz] = av.w;
        };
        auto load_w = [&](unsigned buf, unsigned sub_w_off) {
            uint2 wv = *reinterpret_cast<const uint2 *>(w_ptr + sub_w_off);
            w_lds[buf][c][0][r_w_swiz] = wv.x & 0x0f0f0f0fu;
            w_lds[buf][c][1][r_w_swiz] = (wv.x >> 4) & 0x0f0f0f0fu;
            w_lds[buf][c][2][r_w_swiz] = wv.y & 0x0f0f0f0fu;
            w_lds[buf][c][3][r_w_swiz] = (wv.y >> 4) & 0x0f0f0f0fu;
        };
        auto compute_buf = [&](unsigned buf, int32_t dot[4][4], bool do_load, unsigned sub_a,
                               unsigned sub_w) {
#pragma unroll
            for (unsigned cg = 0; cg < 4; ++cg) {
                unsigned ra = (tm * 4u) ^ (cg << 3);
                unsigned rw = (tn * 4u) ^ (cg << 3);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    uint4 v4 = *reinterpret_cast<const uint4 *>(&a_lds[buf][cg][j][ra]);
                    uint4 w4 = *reinterpret_cast<const uint4 *>(&w_lds[buf][cg][j][rw]);
                    uint32_t av[4] = {v4.x, v4.y, v4.z, v4.w};
                    uint32_t wv[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                    for (unsigned rm = 0; rm < 4; ++rm)
#pragma unroll
                        for (unsigned rn = 0; rn < 4; ++rn)
                            dot[rm][rn] = __builtin_amdgcn_sdot4(wv[rn], av[rm], dot[rm][rn], false);
                }
                if (do_load) {
                    if (cg == 0)
                        load_a(buf ^ 1u, sub_a);
                    else if (cg == 1)
                        load_w(buf ^ 1u, sub_w);
                }
            }
        };

        // Prime buffer zero once. While the final substep reads buffer one,
        // buffer zero is free for the first substep of the following group.
        if constexpr (NextGroup) {
            load_a(0, 0u);
            load_w(0, 0u);
        }
        float acc[4][4];
#pragma unroll
        for (unsigned rm = 0; rm < 4; ++rm)
#pragma unroll
            for (unsigned rn = 0; rn < 4; ++rn)
                acc[rm][rn] = 0.0f;

        for (unsigned g = 0; g < groups; ++g) {
            int32_t dot[4][4];
#pragma unroll
            for (unsigned rm = 0; rm < 4; ++rm)
#pragma unroll
                for (unsigned rn = 0; rn < 4; ++rn)
                    dot[rm][rn] = 0;

            if constexpr (!NextGroup) {
                load_a(0, 0u);
                load_w(0, 0u);
            }
            __syncthreads();
            compute_buf(0, dot, true, 16u, 8u);
            __syncthreads();
            compute_buf(1, dot, true, 32u, 16u);
            __syncthreads();
            // Benchmark-only alternatives for the aligned 64x64 path. Start
            // the metadata load halfway through the group's dot products.
            uint4 pv;
            if constexpr (EarlyMetadata)
                pv = *reinterpret_cast<const uint4 *>(p_ptr);
            compute_buf(0, dot, true, 48u, 24u);
            __syncthreads();
            // Repeat the current addresses on the last group to keep the
            // unrolled load schedule uniform without reading beyond K.
            const bool more = g + 1 < groups;
            compute_buf(1, dot, NextGroup, more ? kAGroupStep : 0, more ? kWGroupStep : 0);

            // Apply group offset and scale in exact Grouped FP32 order.
            float s_val[4], o_val[4];
            if constexpr (!EarlyMetadata)
                pv = *reinterpret_cast<const uint4 *>(p_ptr);
            const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
            for (unsigned rn = 0; rn < 4; ++rn) {
                s_val[rn] = float(__builtin_bit_cast(_Float16, uint16_t(words[rn] & 0xffffu)));
                o_val[rn] = float(__builtin_bit_cast(_Float16, uint16_t(words[rn] >> 16)));
            }
#pragma unroll
            for (unsigned rm = 0; rm < 4; ++rm) {
                int32_t sum_g;
                if constexpr (ShareSums) {
                    // Load one sum per lane and broadcast from lanes 0..3 in each row.
                    int32_t value = s_ptr[size_t(tn & 3u) * stride_sums];
                    sum_g = __builtin_amdgcn_ds_bpermute(((tid & 48u) + rm) * 4u, value);
                } else {
                    sum_g = s_ptr[size_t(rm) * stride_sums];
                }
#pragma unroll
                for (unsigned rn = 0; rn < 4; ++rn)
                    acc[rm][rn] += (dot[rm][rn] + sum_g * o_val[rn]) * s_val[rn];
            }

            a_ptr += kAGroupStep;
            w_ptr += kWGroupStep;
            p_ptr += Rows;
            s_ptr += 1;
        }

#pragma unroll
        for (unsigned rm = 0; rm < 4; ++rm) {
            unsigned gm = m_base + tm * 4u + rm;
            float scale_x = sx[gm];
            if constexpr (FuseGateUp) {
                // Every 4-column register tile owns two complete (gate, up) pairs.
#pragma unroll
                for (unsigned rn = 0; rn < 4; rn += 2) {
                    float z = swiglu(acc[rm][rn] * scale_x, acc[rm][rn + 1] * scale_x);
                    out[size_t(gm) * stride_out + (n_base + tn * 4u + rn) / 2] = z;
                }
            } else {
#pragma unroll
                for (unsigned rn = 0; rn < 4; ++rn)
                    out[size_t(gm) * stride_out + n_base + tn * 4u + rn] = acc[rm][rn] * scale_x;
            }
        }
        return;
    }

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
    // The 128x64 benchmark tile spills with two K steps in flight on gfx906.
    constexpr int kUnroll = TileM == 128 ? 1 : (!Aligned || RegM * RegN > 16 || (TileM == 32 && RegM * RegN == 16)) ? 2 : TileM == 64 ? 16 : 4;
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

struct SplitGLinearStore {
    template <unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN>
    __device__ __forceinline__ void operator()(uint32_t *, const float (&acc)[RegM][RegN],
                                               const float *sx, unsigned m, unsigned n,
                                               unsigned n_base, unsigned tm, unsigned tn,
                                               unsigned, unsigned stride_out, float *out) const {
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm) {
            unsigned gm = tm * RegM + rm;
            if (gm < m) {
                float scale_x = sx[gm];
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn) {
                    unsigned gn = n_base + tn * RegN + rn;
                    if (gn < n)
                        out[size_t(gm) * stride_out + gn] = acc[rm][rn] * scale_x;
                }
            }
        }
    }
};

// 2-barrier in-block Split-K GEMM for small-M repacked (weight_group<128>) W4A8 projections.
// SplitG waves cooperate on one K-group g (exact int32 reduction via each wave's own w_lds[sub_id]),
// then wave 0 accumulates (dot + sum * offset) * scale in exact g = 0 .. groups - 1 FP32 order.
// Matches gemm_ref bit-for-bit (memcmp == 0) with zero register spill and Wave64 lockstep.
template <unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN,
          unsigned SplitG, int MinBlocks, int CUnroll = 4, bool Prefetch = false,
          typename StoreOp = SplitGLinearStore, bool OneBarrier = false>
__global__ __launch_bounds__(SplitG * (TileM / RegM) * (TileN / RegN), MinBlocks)
void gemm_splitg_smallm(const uint32_t *__restrict__ codes, const Params *__restrict__ params,
                        const uint32_t *__restrict__ a, unsigned stride_a_words,
                        const int32_t *__restrict__ sums, unsigned stride_sums,
                        const float *__restrict__ sx, unsigned m, unsigned n, unsigned groups,
                        float *__restrict__ out, unsigned stride_out,
                        StoreOp store = StoreOp{}) {
    static_assert(SplitG == 2 || SplitG == 4);
    static_assert(!OneBarrier || std::is_same_v<StoreOp, SplitGLinearStore>);
    constexpr unsigned ThreadsM = TileM / RegM;
    constexpr unsigned ThreadsN = TileN / RegN;
    constexpr unsigned WaveThreads = ThreadsM * ThreadsN;
    static_assert(WaveThreads == 64);
    constexpr unsigned SubsPerWave = 4u / SplitG;
    constexpr unsigned kASt = (TileM == 16) ? 24u : (TileM == 8) ? 12u : 6u;
    constexpr unsigned kWG = kProjectionRows;
    constexpr unsigned kALoads = (TileM * 4u) / WaveThreads;
    constexpr unsigned kWLoads = (TileN * 2u) / WaveThreads;
    static_assert(TileM * 4u % WaveThreads == 0 || TileM == 8 || TileM == 4);
    static_assert(TileN * 2u % WaveThreads == 0);
    constexpr unsigned kALoadsEff = (TileM * 4u >= WaveThreads) ? kALoads : 1u;
    constexpr bool kExactA = (TileM * 4u >= WaveThreads);

    unsigned tid = threadIdx.x;
    unsigned sub_id = tid / WaveThreads;
    unsigned wtid = tid % WaveThreads;
    unsigned tm = wtid / ThreadsN;
    unsigned tn = wtid % ThreadsN;
    unsigned n_base = blockIdx.x * TileN;

    __shared__ __align__(16) uint32_t a_lds[SplitG][4][4][kASt];
    __shared__ __align__(16) uint32_t w_lds[SplitG][2][8][TileN];
    __shared__ __align__(16) int32_t red_lds[OneBarrier ? 2 : 1][OneBarrier ? (SplitG - 1) : 1]
                                            [OneBarrier ? (WaveThreads * RegM * RegN) : 1];

    unsigned a_lm[kALoadsEff], a_c[kALoadsEff];
    const uint32_t *a_ptr[kALoadsEff];
#pragma unroll
    for (unsigned i = 0; i < kALoadsEff; ++i) {
        unsigned idx = i * WaveThreads + wtid;
        unsigned cidx = (TileM == 4) ? (wtid & 15u) : ((kExactA || idx < TileM * 4u) ? idx : 0u);
        a_lm[i] = cidx / 4u;
        a_c[i] = cidx % 4u;
        unsigned gm = (a_lm[i] < m) ? a_lm[i] : (m - 1u);
        a_ptr[i] = a + size_t(gm) * stride_a_words + size_t(sub_id * SubsPerWave) * 16u + a_c[i] * 4u;
    }

    unsigned w_c[kWLoads], w_r[kWLoads];
    const uint32_t *w_ptr[kWLoads];
#pragma unroll
    for (unsigned i = 0; i < kWLoads; ++i) {
        unsigned idx = i * WaveThreads + wtid;
        unsigned ln = idx / 2u;
        w_c[i] = idx % 2u;
        w_r[i] = ln ^ (w_c[i] << (TileN >= 32 ? 4 : 3));
        w_ptr[i] = codes + size_t(weight_group<kWG>(n_base + ln, groups, 0)) * 32u +
                   size_t(sub_id * SubsPerWave) * 8u + w_c[i] * 4u;
    }

    const Params *p_ptr = params + weight_group<kWG>(n_base + tn * RegN, groups, 0);
    const int32_t *s_ptr = sums + size_t(tm * RegM) * stride_sums;

    auto issue_a = [&](uint4 av[kALoadsEff], unsigned sub_off) {
#pragma unroll
        for (unsigned i = 0; i < kALoadsEff; ++i)
            if (TileM == 4 || kExactA || (i * WaveThreads + wtid) < TileM * 4u)
                av[i] = *reinterpret_cast<const uint4 *>(__builtin_assume_aligned(a_ptr[i] + sub_off, 16));
    };
    auto issue_w = [&](uint4 wv[kWLoads], unsigned sub_off) {
#pragma unroll
        for (unsigned i = 0; i < kWLoads; ++i)
            wv[i] = *reinterpret_cast<const uint4 *>(__builtin_assume_aligned(w_ptr[i] + sub_off, 16));
    };
    auto store_lds = [&](const uint4 av[kALoadsEff], const uint4 wv[kWLoads]) {
#pragma unroll
        for (unsigned i = 0; i < kALoadsEff; ++i) {
            if (TileM == 4 || kExactA || (i * WaveThreads + wtid) < TileM * 4u) {
                unsigned c = a_c[i], lm = a_lm[i];
                a_lds[sub_id][c][0][lm] = av[i].x;
                a_lds[sub_id][c][1][lm] = av[i].y;
                a_lds[sub_id][c][2][lm] = av[i].z;
                a_lds[sub_id][c][3][lm] = av[i].w;
            }
        }
#pragma unroll
        for (unsigned i = 0; i < kWLoads; ++i) {
            unsigned c = w_c[i], r = w_r[i];
            w_lds[sub_id][c][0][r] = wv[i].x & 0x0f0f0f0fu;
            w_lds[sub_id][c][1][r] = (wv[i].x >> 4) & 0x0f0f0f0fu;
            w_lds[sub_id][c][2][r] = wv[i].y & 0x0f0f0f0fu;
            w_lds[sub_id][c][3][r] = (wv[i].y >> 4) & 0x0f0f0f0fu;
            w_lds[sub_id][c][4][r] = wv[i].z & 0x0f0f0f0fu;
            w_lds[sub_id][c][5][r] = (wv[i].z >> 4) & 0x0f0f0f0fu;
            w_lds[sub_id][c][6][r] = wv[i].w & 0x0f0f0f0fu;
            w_lds[sub_id][c][7][r] = (wv[i].w >> 4) & 0x0f0f0f0fu;
        }
        // Prevent Wave64 compiler reordering of wrapped LDS writes past load_dot reads.
        asm volatile("" ::: "memory");
    };

    auto load_dot = [&](unsigned c, int32_t dot[RegM][RegN]) {
        unsigned cw = c >> 1;
        unsigned jw_base = (c & 1u) << 2;
        unsigned rw = (tn * RegN) ^ (cw << (TileN >= 32 ? 4 : 3));
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            uint32_t av[RegM], wv[RegN];
            const uint32_t *ap = &a_lds[sub_id][c][j][tm * RegM];
            if constexpr (RegM == 1) {
                av[0] = *ap;
            } else if constexpr (RegM == 2) {
                uint2 v2 = *reinterpret_cast<const uint2 *>(ap);
                av[0] = v2.x;
                av[1] = v2.y;
            } else {
                uint4 v4 = *reinterpret_cast<const uint4 *>(ap);
                av[0] = v4.x;
                av[1] = v4.y;
                av[2] = v4.z;
                av[3] = v4.w;
            }
            const uint32_t *wp = &w_lds[sub_id][cw][jw_base + j][rw];
            if constexpr (RegN == 2) {
                uint2 v2 = *reinterpret_cast<const uint2 *>(wp);
                wv[0] = v2.x;
                wv[1] = v2.y;
            } else {
                uint4 v4 = *reinterpret_cast<const uint4 *>(wp);
                wv[0] = v4.x;
                wv[1] = v4.y;
                wv[2] = v4.z;
                wv[3] = v4.w;
            }
#pragma unroll
            for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn)
                    dot[rm][rn] = __builtin_amdgcn_sdot4(wv[rn], av[rm], dot[rm][rn], false);
        }
    };

    auto compute_sub = [&](int32_t dot[RegM][RegN]) {
        if constexpr (CUnroll == 2) {
#pragma clang loop unroll_count(2)
            for (unsigned c = 0; c < 4; ++c)
                load_dot(c, dot);
        } else {
#pragma unroll
            for (unsigned c = 0; c < 4; ++c)
                load_dot(c, dot);
        }
    };

    float acc[RegM][RegN];
#pragma unroll
    for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
        for (unsigned rn = 0; rn < RegN; ++rn)
            acc[rm][rn] = 0.0f;

    uint4 pf_a[kALoadsEff], pf_w[kWLoads];
    if constexpr (Prefetch) {
        issue_a(pf_a, 0u);
        issue_w(pf_w, 0u);
    }

#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < groups; ++g) {
        int32_t dot[RegM][RegN];
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn)
                dot[rm][rn] = 0;

        if constexpr (Prefetch && SubsPerWave == 2) {
            store_lds(pf_a, pf_w);
            issue_a(pf_a, 16u);
            issue_w(pf_w, 8u);
            compute_sub(dot);
            store_lds(pf_a, pf_w);
            if (g + 1 < groups) {
                issue_a(pf_a, 64u);
                issue_w(pf_w, 32u * kWG);
            }
            compute_sub(dot);
        } else if constexpr (Prefetch && SubsPerWave == 1) {
            store_lds(pf_a, pf_w);
            if (g + 1 < groups) {
                issue_a(pf_a, 64u);
                issue_w(pf_w, 32u * kWG);
            }
            compute_sub(dot);
        } else {
            for (unsigned s = 0; s < SubsPerWave; ++s) {
                uint4 av_g[kALoadsEff], wv_g[kWLoads];
                issue_a(av_g, s * 16u);
                issue_w(wv_g, s * 8u);
                store_lds(av_g, wv_g);
                compute_sub(dot);
            }
        }

        // Single Wave64 per sub_id finishes compute_sub in lockstep before writing partial sums.
        if constexpr (OneBarrier) {
            unsigned rbuf = g & 1u;
            if (sub_id > 0) {
                int32_t *dst = &red_lds[rbuf][sub_id - 1][wtid * (RegM * RegN)];
#pragma unroll
                for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; ++rn)
                        dst[rm * RegN + rn] = dot[rm][rn];
            }
            __syncthreads();
            if (sub_id == 0) {
#pragma unroll
                for (unsigned w = 1; w < SplitG; ++w) {
                    const int32_t *src = &red_lds[rbuf][w - 1][wtid * (RegM * RegN)];
#pragma unroll
                    for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                        for (unsigned rn = 0; rn < RegN; ++rn)
                            dot[rm][rn] += src[rm * RegN + rn];
                }
                float s_val[RegN], o_val[RegN];
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn) {
                    Params p = p_ptr[rn];
                    s_val[rn] = float(p.scale);
                    o_val[rn] = float(p.offset);
                }
#pragma unroll
                for (unsigned rm = 0; rm < RegM; ++rm) {
                    unsigned gm = tm * RegM + rm;
                    int32_t sum_g = (gm < m) ? s_ptr[size_t(rm) * stride_sums] : 0;
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; ++rn)
                        acc[rm][rn] += (dot[rm][rn] + sum_g * o_val[rn]) * s_val[rn];
                }
                p_ptr += kWG;
                s_ptr += 1;
            }
        } else {
            if (sub_id > 0) {
                int32_t *dst = reinterpret_cast<int32_t *>(&w_lds[sub_id][0][0][0]) +
                               wtid * (RegM * RegN);
#pragma unroll
                for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; ++rn)
                        dst[rm * RegN + rn] = dot[rm][rn];
            }
            __syncthreads();
            if (sub_id == 0) {
#pragma unroll
                for (unsigned w = 1; w < SplitG; ++w) {
                    const int32_t *src = reinterpret_cast<const int32_t *>(&w_lds[w][0][0][0]) +
                                         wtid * (RegM * RegN);
#pragma unroll
                    for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                        for (unsigned rn = 0; rn < RegN; ++rn)
                            dot[rm][rn] += src[rm * RegN + rn];
                }
                float s_val[RegN], o_val[RegN];
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn) {
                    Params p = p_ptr[rn];
                    s_val[rn] = float(p.scale);
                    o_val[rn] = float(p.offset);
                }
#pragma unroll
                for (unsigned rm = 0; rm < RegM; ++rm) {
                    unsigned gm = tm * RegM + rm;
                    int32_t sum_g = (gm < m) ? s_ptr[size_t(rm) * stride_sums] : 0;
#pragma unroll
                    for (unsigned rn = 0; rn < RegN; ++rn)
                        acc[rm][rn] += (dot[rm][rn] + sum_g * o_val[rn]) * s_val[rn];
                }
                p_ptr += kWG;
                s_ptr += 1;
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned i = 0; i < kALoadsEff; ++i)
            a_ptr[i] += 64u;
#pragma unroll
        for (unsigned i = 0; i < kWLoads; ++i)
            w_ptr[i] += 32u * kWG;
    }

    if (sub_id == 0)
        store.template operator()<TileM, TileN, RegM, RegN>(
            reinterpret_cast<uint32_t *>(w_lds), acc, sx, m, n, n_base, tm, tn, wtid, stride_out,
            out);
}

#endif // __HIPCC__

} // namespace muse

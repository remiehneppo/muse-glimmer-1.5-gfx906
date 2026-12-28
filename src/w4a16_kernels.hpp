#pragma once
#include "bench_input.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace muse {

inline uint16_t host_f32_to_bf16_rtne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return uint16_t((u >> 16) | 0x0040u);
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + rounding_bias) >> 16);
}

inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float host_round_bf16_f32(float v) {
    return host_bf16_to_f32(host_f32_to_bf16_rtne(v));
}

// Exact CPU BF16 reference for W4A16 GEMM (mi50-v1 interleaved W4 codes + F16 (scale, offset)
// pairs, BF16 activations, FP32 accumulation, optional BF16 output rounding).
inline std::vector<float> w4a16_project_cpu(const uint32_t *codes, const Params *params,
                                            const uint16_t *x_bf16, unsigned stride_x, unsigned m,
                                            unsigned n, unsigned k, bool round_out_bf16 = false) {
    unsigned groups = k / 256;
    std::vector<float> out(size_t(m) * n, 0.0f);
    for (unsigned row = 0; row < n; ++row) {
        std::vector<float> acc(m, 0.0f);
        for (unsigned g = 0; g < groups; ++g) {
            size_t j = size_t(row) * groups + g;
            float s = float(params[j].scale);
            float o = float(params[j].offset);
            float lut[16];
            for (int q = 0; q < 16; ++q)
                lut[q] = host_round_bf16_f32((float(q) + o) * s);
            const uint32_t *row_w = codes + j * 32;
            for (unsigned lane = 0; lane < 32; ++lane) {
                uint32_t w = row_w[lane];
                for (int half = 0; half < 2; ++half) {
                    for (int b = 0; b < 4; ++b) {
                        int q = int((w >> (b * 8 + half * 4)) & 15u);
                        float wt = lut[q];
                        unsigned col = g * 256 + lane * 8 + half * 4 + b;
                        for (unsigned tok = 0; tok < m; ++tok) {
                            float xv = host_bf16_to_f32(x_bf16[size_t(tok) * stride_x + col]);
                            acc[tok] += wt * xv;
                        }
                    }
                }
            }
        }
        for (unsigned tok = 0; tok < m; ++tok) {
            float v = round_out_bf16 ? host_round_bf16_f32(acc[tok]) : acc[tok];
            out[size_t(tok) * n + row] = v;
        }
    }
    return out;
}

inline std::vector<float> bf16_linear_cpu(const uint16_t *w_bf16, const uint16_t *x_bf16,
                                          unsigned stride_x, unsigned m, unsigned n, unsigned k,
                                          bool round_out_bf16 = false) {
    std::vector<float> out(size_t(m) * n, 0.0f);
    for (unsigned tok = 0; tok < m; ++tok) {
        const uint16_t *xr = x_bf16 + size_t(tok) * stride_x;
        for (unsigned row = 0; row < n; ++row) {
            const uint16_t *wr = w_bf16 + size_t(row) * k;
            float sum = 0.0f;
            for (unsigned col = 0; col < k; ++col)
                sum += host_bf16_to_f32(wr[col]) * host_bf16_to_f32(xr[col]);
            out[size_t(tok) * n + row] = round_out_bf16 ? host_round_bf16_f32(sum) : sum;
        }
    }
    return out;
}

#ifdef __HIPCC__

__device__ __forceinline__ float round_bf16_dev(float v) {
    unsigned b = __float_as_uint(v);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

using F16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ F16x2 cvt_pk_f16(float a, float b) {
    return __builtin_bit_cast(F16x2, __builtin_amdgcn_cvt_pkrtz(a, b));
}

__device__ __forceinline__ F16x2 pk_bf16_to_f16x2(uint32_t x2) {
    return cvt_pk_f16(__uint_as_float(x2 << 16), __uint_as_float(x2 & 0xffff0000u));
}

__device__ __forceinline__ F16x2 pk_bf16_pair_to_f16x2(uint32_t a_lo, uint32_t a_hi,
                                                      bool high_half) {
    if (high_half)
        return cvt_pk_f16(__uint_as_float(a_lo & 0xffff0000u),
                          __uint_as_float(a_hi & 0xffff0000u));
    return cvt_pk_f16(__uint_as_float(a_lo << 16), __uint_as_float(a_hi << 16));
}

__device__ __forceinline__ F16x2 deq_bf16_pair_f16x2(uint32_t w, unsigned shift, float of,
                                                     float sc) {
    int q0 = int((w >> shift) & 15u);
    int q1 = int((w >> (shift + 16u)) & 15u);
    return cvt_pk_f16(round_bf16_dev((float(q0) + of) * sc),
                      round_bf16_dev((float(q1) + of) * sc));
}

// Fast magic-trick FP16 dequant: extracts integer nibbles q in [0..15] via 0x64006400,
// subtracts 1024.0 FIRST (never fold offset before subtract — ULP at 1024 is 1.0!),
// then applies q * scale + (offset * scale) in packed FP16.
__device__ __forceinline__ F16x2 deq_fast_f16_pair(uint32_t w, unsigned shift, F16x2 sc2,
                                                   F16x2 off_sc2) {
    uint32_t pair = ((w >> shift) & 0x000F000Fu) | 0x64006400u;
    F16x2 q = __builtin_bit_cast(F16x2, pair) + F16x2{_Float16(-1024.0f), _Float16(-1024.0f)};
    return q * sc2 + off_sc2;
}

// Repack a chunk of `kProjectionRows` (128-row) tiles from row-major [rows, groups]
// to tile-interleaved weight_group<kProjectionRows>(row, groups, g).
__global__ __launch_bounds__(256)
void repack_w4a16_tiles_kernel(const uint4 *__restrict__ codes, const Params *__restrict__ params,
                               uint4 *__restrict__ packed_codes,
                               Params *__restrict__ packed_params, unsigned groups) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = t / 8u;
    unsigned j = weight_group<kProjectionRows>(i / groups, groups, i % groups);
    packed_codes[j * 8u + (t & 7u)] = codes[t];
    if ((t & 7u) == 0u)
        packed_params[j] = params[i];
}

// Repack an entire [n, k] W4 matrix in VRAM in-place using a temporary device buffer.
// Requires n % kProjectionRows == 0 and k % 256 == 0.
inline hipError_t repack_w4a16_projection(hipStream_t stream, uint32_t *codes, Params *params,
                                          unsigned n, unsigned k, void *scratch,
                                          size_t scratch_bytes) {
    if ((n % kProjectionRows) != 0u || (k % 256u) != 0u)
        return hipErrorInvalidValue;
    unsigned groups = k / 256u;
    unsigned total_tiles = n / kProjectionRows;
    size_t tile_code_bytes = size_t(kProjectionRows) * groups * 128u;
    size_t tile_param_bytes = size_t(kProjectionRows) * groups * sizeof(Params);
    size_t tile_total_bytes = ((tile_code_bytes + 255u) & ~size_t(255u)) +
                              ((tile_param_bytes + 255u) & ~size_t(255u));
    unsigned max_tiles = unsigned(scratch_bytes / tile_total_bytes);
    if (max_tiles == 0u)
        return hipErrorInvalidValue;
    size_t code_buf_bytes = size_t(max_tiles) * tile_code_bytes;
    size_t code_buf_aligned = (code_buf_bytes + 255u) & ~size_t(255u);
    auto *tmp_codes = static_cast<uint8_t *>(scratch);
    auto *tmp_params = reinterpret_cast<Params *>(tmp_codes + code_buf_aligned);

    for (unsigned t0 = 0; t0 < total_tiles; t0 += max_tiles) {
        unsigned cnt = (total_tiles - t0 < max_tiles) ? (total_tiles - t0) : max_tiles;
        size_t row_off = size_t(t0) * kProjectionRows;
        size_t grp_off = row_off * groups;
        uint32_t *c_ptr = codes + grp_off * 32u;
        Params *p_ptr = params + grp_off;
        unsigned blocks = (cnt * kProjectionRows * groups) / 32u;
        hipLaunchKernelGGL(repack_w4a16_tiles_kernel, dim3(blocks), dim3(256), 0, stream,
                           reinterpret_cast<const uint4 *>(c_ptr), p_ptr,
                           reinterpret_cast<uint4 *>(tmp_codes), tmp_params, groups);
        hipError_t err = hipMemcpyAsync(c_ptr, tmp_codes, size_t(cnt) * tile_code_bytes,
                                        hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess)
            return err;
        err = hipMemcpyAsync(p_ptr, tmp_params, size_t(cnt) * tile_param_bytes,
                             hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess)
            return err;
    }
    return hipSuccess;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rtne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return uint16_t((u >> 16) | 0x0040u);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + bias) >> 16);
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// Convert FP32 tensor [count] -> BF16 [count].
__global__ void f32_to_bf16_kernel(const float *src, uint16_t *dst, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = f32_to_bf16_rtne(src[i]);
}

// W4A16 BF16 weight-only GEMM kernel reading mi50-v1 interleaved W4 weights via 64-bit
// `uint2` loads (16 lanes/row) + VALU BF16 dequant (avoids ds_bpermute LDS-pipe bottleneck)
// + packed-BF16 LDS with bank-conflict-free ds_read_b64 across tokens.
// Preserves exact Meta BF16 dequant `bf16((q + o) * s)` * BF16(x) with FP32 accumulation.
template <int TileM, int MSub, int RowTile, bool OutBf16, unsigned Rows = 1>
__launch_bounds__(256, 2)
__global__ void w4a16_gemm_small_m(const uint32_t *codes, const Params *params,
                                   const uint16_t *x_bf16, unsigned stride_x, unsigned m,
                                   unsigned n, unsigned groups, void *out, unsigned stride_out) {
    static_assert(TileM == 1 || TileM == 4 || TileM == 8 || TileM == 16);
    static_assert(TileM % MSub == 0);
    static_assert(MSub == 1 || MSub == 4 || MSub == 8 || MSub == 16);
    static_assert(RowTile >= 1 && RowTile <= 4);

    constexpr int MG = TileM / MSub;
    constexpr int ThreadsPerMG = 256 / MG;
    constexpr int SlotsPerMG = ThreadsPerMG / 16;
    constexpr int Pairs = (TileM + 1) / 2;
    constexpr int SubPairs = (MSub + 1) / 2;
    constexpr int LdsStride = (Pairs == 1) ? 1 : (Pairs == 2) ? 2 : (Pairs == 4) ? 6 : 10;

    int tid = threadIdx.x;
    int m_gid = tid / ThreadsPerMG;
    int local_tid = tid - m_gid * ThreadsPerMG;
    int l16 = local_tid & 15;
    int slot = local_tid >> 4;
    unsigned row_base = blockIdx.x * unsigned(SlotsPerMG * RowTile) + unsigned(slot * RowTile);
    unsigned m_base = blockIdx.y * unsigned(TileM);
    unsigned m_count = (m_base < m) ? min(unsigned(TileM), m - m_base) : 0u;
    int tm_base = m_gid * MSub;

    __shared__ uint32_t x2_lds[16][16][LdsStride];

    float acc[RowTile][MSub];
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
#pragma unroll
        for (int tm = 0; tm < MSub; ++tm)
            acc[r][tm] = 0.0f;
    }

    int c16_w = tid & 15;
    int l16_w = tid >> 4;
    for (unsigned g = 0; g < groups; ++g) {
        size_t col_global = size_t(g) * 256 + unsigned(tid);
        if constexpr (TileM == 1) {
            uint16_t b0 = (0u < m_count) ? x_bf16[size_t(m_base) * stride_x + col_global] : 0u;
            x2_lds[c16_w][l16_w][0] = uint32_t(b0);
        } else {
#pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                unsigned tm0 = unsigned(p * 2);
                unsigned tm1 = tm0 + 1u;
                uint16_t b0 = (tm0 < m_count)
                                  ? x_bf16[size_t(m_base + tm0) * stride_x + col_global]
                                  : 0u;
                uint16_t b1 = (tm1 < m_count)
                                  ? x_bf16[size_t(m_base + tm1) * stride_x + col_global]
                                  : 0u;
                x2_lds[c16_w][l16_w][p] = uint32_t(b0) | (uint32_t(b1) << 16);
            }
        }
        __syncthreads();

        float s_arr[RowTile];
        float o_arr[RowTile];
        uint2 w_pair[RowTile];
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
            unsigned row = row_base + unsigned(r);
            if (row < n) {
                size_t j = weight_group<Rows>(row, groups, g);
                Params p = params[j];
                s_arr[r] = float(p.scale);
                o_arr[r] = float(p.offset);
                w_pair[r] = *reinterpret_cast<const uint2 *>(codes + j * 32 + l16 * 2);
            } else {
                s_arr[r] = 0.0f;
                o_arr[r] = 0.0f;
                w_pair[r] = make_uint2(0u, 0u);
            }
        }

#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            uint32_t w_cur[RowTile];
#pragma unroll
            for (int r = 0; r < RowTile; ++r)
                w_cur[r] = (wi == 0) ? w_pair[r].x : w_pair[r].y;

#pragma clang loop unroll(disable)
            for (int c8 = 0; c8 < 8; ++c8) {
                int c16 = wi * 8 + c8;
                float xv[MSub];
                if constexpr (MSub == 1) {
                    uint32_t packed = x2_lds[c16][l16][0];
                    xv[0] = __uint_as_float(packed << 16);
                } else {
                    const uint32_t *xp = &x2_lds[c16][l16][tm_base >> 1];
#pragma unroll
                    for (int p = 0; p < SubPairs; p += 2) {
                        uint2 p2 = *reinterpret_cast<const uint2 *>(xp + p);
                        xv[p * 2 + 0] = __uint_as_float(p2.x << 16);
                        xv[p * 2 + 1] = __uint_as_float(p2.x & 0xffff0000u);
                        xv[p * 2 + 2] = __uint_as_float(p2.y << 16);
                        xv[p * 2 + 3] = __uint_as_float(p2.y & 0xffff0000u);
                    }
                }

                int half = (c8 >> 2) & 1;
                int b = c8 & 3;
                int shift = b * 8 + half * 4;

#pragma unroll
                for (int r = 0; r < RowTile; ++r) {
                    int q = int((w_cur[r] >> shift) & 15u);
                    float wt = round_bf16_dev((float(q) + o_arr[r]) * s_arr[r]);
#pragma unroll
                    for (int tm = 0; tm < MSub; ++tm)
                        acc[r][tm] = fmaf(wt, xv[tm], acc[r][tm]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
        unsigned row = row_base + unsigned(r);
        if (row < n) {
#pragma unroll
            for (int tm = 0; tm < MSub; ++tm) {
                unsigned tok_local = unsigned(tm_base + tm);
                if (tok_local < m_count) {
                    float val = acc[r][tm];
                    val += __shfl_down(val, 8, 16);
                    val += __shfl_down(val, 4, 16);
                    val += __shfl_down(val, 2, 16);
                    val += __shfl_down(val, 1, 16);
                    if (l16 == 0) {
                        size_t out_idx = size_t(m_base + tok_local) * stride_out + row;
                        if constexpr (OutBf16) {
                            static_cast<uint16_t *>(out)[out_idx] = f32_to_bf16_rtne(val);
                        } else {
                            static_cast<float *>(out)[out_idx] = val;
                        }
                    }
                }
            }
        }
    }
}

// SplitG W4A16 fdot2 kernel on weight_group<kProjectionRows>-repacked weights.
// Uses exact Meta BF16 dequant `bf16((q + o) * s)` packed into FP16 (0-ULP mantissa loss
// for normal BF16), halved w_lds (16 waves/CU), paired columns (c0,c2),(c1,c3),(c4,c6),(c5,c7),
// zero in-loop __syncthreads(), and a single epilogue barrier across SplitG waves.
template <unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN,
          unsigned SplitG, int MinBlocks, bool OutBf16, bool PrefetchW = true,
          bool FastF16Dequant = false>
__global__ __launch_bounds__(SplitG * (TileM / RegM) * (TileN / RegN), MinBlocks)
void w4a16_splitg_fdot2(const uint32_t *__restrict__ codes, const Params *__restrict__ params,
                        const uint16_t *__restrict__ x_bf16, unsigned stride_x,
                        unsigned m, unsigned n, unsigned groups,
                        void *__restrict__ out, unsigned stride_out) {
    static_assert(SplitG == 4);
    constexpr unsigned ThreadsM = TileM / RegM;
    constexpr unsigned ThreadsN = TileN / RegN;
    constexpr unsigned WaveThreads = ThreadsM * ThreadsN;
    static_assert(WaveThreads == 64);
    constexpr unsigned kASt = (TileM == 16) ? 18u : (TileM == 8) ? 10u : 6u;
    constexpr unsigned kWG = kProjectionRows;
    constexpr unsigned kAItems = TileM * 4u;
    constexpr unsigned kWItems = TileN * 2u;
    constexpr unsigned kALoads = (kAItems >= WaveThreads) ? (kAItems / WaveThreads) : 1u;
    constexpr unsigned kWLoads = kWItems / WaveThreads;
    static_assert(kWItems % WaveThreads == 0);
    constexpr unsigned kHalves = 8u / SplitG;

    unsigned tid = threadIdx.x;
    unsigned sub_id = tid / WaveThreads;
    unsigned wtid = tid % WaveThreads;
    unsigned tm = wtid / ThreadsN;
    unsigned tn = wtid % ThreadsN;
    unsigned n_base = blockIdx.x * TileN;

    __shared__ __align__(16) uint32_t w_lds[SplitG][2][8][TileN];
    __shared__ __align__(16) uint32_t a_lds[SplitG][4][4][kASt];
    static_assert(sizeof(w_lds[0]) >= WaveThreads * RegM * RegN * sizeof(float));

    float acc[RegM][RegN];
#pragma unroll
    for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
        for (unsigned rn = 0; rn < RegN; ++rn)
            acc[rm][rn] = 0.0f;

    unsigned w_c[kWLoads], w_r[kWLoads];
    const uint32_t *w_ptr[kWLoads];
    const Params *p_ptr[kWLoads];
#pragma unroll
    for (unsigned i = 0; i < kWLoads; ++i) {
        unsigned idx = i * WaveThreads + wtid;
        unsigned ln = idx / 2u;
        w_c[i] = idx % 2u;
        w_r[i] = ln ^ (w_c[i] << (TileN >= 32 ? 4 : 3));
        unsigned wg = weight_group<kWG>(n_base + ln, groups, 0);
        w_ptr[i] = codes + size_t(wg) * 32u + size_t(sub_id) * (kHalves * 4u) + w_c[i] * 4u;
        p_ptr[i] = params + wg;
    }

    unsigned a_lm[kALoads], a_c[kALoads];
    const uint32_t *a_ptr[kALoads];
    unsigned s_x32 = stride_x >> 1;
#pragma unroll
    for (unsigned i = 0; i < kALoads; ++i) {
        unsigned idx = (kAItems >= WaveThreads) ? (i * WaveThreads + wtid) : (wtid & (kAItems - 1u));
        a_lm[i] = idx / 4u;
        a_c[i] = idx % 4u;
        unsigned gm = (a_lm[i] < m) ? a_lm[i] : (m - 1u);
        unsigned a_wc = a_c[i] >> 1;
        unsigned a_wi = a_c[i] & 1u;
        a_ptr[i] = reinterpret_cast<const uint32_t *>(x_bf16) + size_t(gm) * s_x32 +
                   size_t(sub_id) * (kHalves * 16u) + a_wc * 16u + a_wi * 4u;
    }

    auto load_w_chunk = [&](uint4 dst_w[kWLoads], Params dst_p[kWLoads], unsigned step_g) {
#pragma unroll
        for (unsigned i = 0; i < kWLoads; ++i) {
            dst_w[i] = *reinterpret_cast<const uint4 *>(
                __builtin_assume_aligned(w_ptr[i] + step_g * 32u * kWG, 16));
            dst_p[i] = p_ptr[i][step_g * kWG];
        }
    };
    auto load_a_chunk = [&](uint4 dst0[kALoads], uint4 dst1[kALoads], unsigned step_g) {
#pragma unroll
        for (unsigned i = 0; i < kALoads; ++i) {
            dst0[i] = *reinterpret_cast<const uint4 *>(
                __builtin_assume_aligned(a_ptr[i] + step_g * 128u, 16));
            dst1[i] = *reinterpret_cast<const uint4 *>(
                __builtin_assume_aligned(a_ptr[i] + step_g * 128u + 8u, 16));
        }
    };

    uint4 w_cur[kWLoads];
    Params p_cur[kWLoads];
    uint4 a_cur0[kALoads], a_cur1[kALoads];
    if constexpr (PrefetchW) {
        load_w_chunk(w_cur, p_cur, 0u);
        load_a_chunk(a_cur0, a_cur1, 0u);
    }

#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < groups; ++g) {
        if constexpr (!PrefetchW) {
            load_w_chunk(w_cur, p_cur, 0u);
            load_a_chunk(a_cur0, a_cur1, 0u);
        }

        uint4 w_nxt[kWLoads];
        Params p_nxt[kWLoads];
        uint4 a_nxt0[kALoads], a_nxt1[kALoads];
        if constexpr (PrefetchW) {
            if (g + 1u < groups) {
                load_w_chunk(w_nxt, p_nxt, 1u);
                load_a_chunk(a_nxt0, a_nxt1, 1u);
            }
        }

#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
#pragma unroll
            for (unsigned i = 0; i < kALoads; ++i) {
                uint4 xv = (h == 0u) ? a_cur0[i] : a_cur1[i];
                F16x2 a0 = pk_bf16_pair_to_f16x2(xv.x, xv.y, false);
                F16x2 a1 = pk_bf16_pair_to_f16x2(xv.x, xv.y, true);
                F16x2 a2 = pk_bf16_pair_to_f16x2(xv.z, xv.w, false);
                F16x2 a3 = pk_bf16_pair_to_f16x2(xv.z, xv.w, true);
                unsigned c = a_c[i], lm = a_lm[i];
                __builtin_memcpy(&a_lds[sub_id][0][c][lm], &a0, 4);
                __builtin_memcpy(&a_lds[sub_id][1][c][lm], &a1, 4);
                __builtin_memcpy(&a_lds[sub_id][2][c][lm], &a2, 4);
                __builtin_memcpy(&a_lds[sub_id][3][c][lm], &a3, 4);
            }

#pragma unroll
            for (unsigned i = 0; i < kWLoads; ++i) {
                float sc = float(p_cur[i].scale);
                float of = float(p_cur[i].offset);
                uint32_t ww0 = (h == 0u) ? w_cur[i].x : w_cur[i].z;
                uint32_t ww1 = (h == 0u) ? w_cur[i].y : w_cur[i].w;
                unsigned c = w_c[i], r = w_r[i];

                F16x2 d0, d1, d2, d3, d4, d5, d6, d7;
                if constexpr (FastF16Dequant) {
                    F16x2 sc2 = cvt_pk_f16(sc, sc);
                    F16x2 osc2 = cvt_pk_f16(of * sc, of * sc);
                    d0 = deq_fast_f16_pair(ww0, 0u, sc2, osc2);
                    d1 = deq_fast_f16_pair(ww0, 8u, sc2, osc2);
                    d2 = deq_fast_f16_pair(ww0, 4u, sc2, osc2);
                    d3 = deq_fast_f16_pair(ww0, 12u, sc2, osc2);
                    d4 = deq_fast_f16_pair(ww1, 0u, sc2, osc2);
                    d5 = deq_fast_f16_pair(ww1, 8u, sc2, osc2);
                    d6 = deq_fast_f16_pair(ww1, 4u, sc2, osc2);
                    d7 = deq_fast_f16_pair(ww1, 12u, sc2, osc2);
                } else {
                    d0 = deq_bf16_pair_f16x2(ww0, 0u, of, sc);
                    d1 = deq_bf16_pair_f16x2(ww0, 8u, of, sc);
                    d2 = deq_bf16_pair_f16x2(ww0, 4u, of, sc);
                    d3 = deq_bf16_pair_f16x2(ww0, 12u, of, sc);
                    d4 = deq_bf16_pair_f16x2(ww1, 0u, of, sc);
                    d5 = deq_bf16_pair_f16x2(ww1, 8u, of, sc);
                    d6 = deq_bf16_pair_f16x2(ww1, 4u, of, sc);
                    d7 = deq_bf16_pair_f16x2(ww1, 12u, of, sc);
                }

                __builtin_memcpy(&w_lds[sub_id][c][0][r], &d0, 4);
                __builtin_memcpy(&w_lds[sub_id][c][1][r], &d1, 4);
                __builtin_memcpy(&w_lds[sub_id][c][2][r], &d2, 4);
                __builtin_memcpy(&w_lds[sub_id][c][3][r], &d3, 4);
                __builtin_memcpy(&w_lds[sub_id][c][4][r], &d4, 4);
                __builtin_memcpy(&w_lds[sub_id][c][5][r], &d5, 4);
                __builtin_memcpy(&w_lds[sub_id][c][6][r], &d6, 4);
                __builtin_memcpy(&w_lds[sub_id][c][7][r], &d7, 4);
            }

            // Prevent Wave64 compiler reordering of wrapped LDS writes before reads.
            asm volatile("" ::: "memory");

#pragma unroll
            for (unsigned wc = 0; wc < 2u; ++wc) {
                unsigned rw = (tn * RegN) ^ (wc << (TileN >= 32 ? 4 : 3));
#pragma unroll
                for (unsigned wi = 0; wi < 2u; ++wi) {
                    unsigned ac = wc * 2u + wi;
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        uint32_t av[RegM], wv[RegN];
                        const uint32_t *ap = &a_lds[sub_id][j][ac][tm * RegM];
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
                        const uint32_t *wp = &w_lds[sub_id][wc][wi * 4u + j][rw];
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
                        for (unsigned rm = 0; rm < RegM; ++rm) {
                            F16x2 ah;
                            __builtin_memcpy(&ah, &av[rm], 4);
#pragma unroll
                            for (unsigned rn = 0; rn < RegN; ++rn) {
                                F16x2 wh;
                                __builtin_memcpy(&wh, &wv[rn], 4);
                                acc[rm][rn] = __builtin_amdgcn_fdot2(wh, ah, acc[rm][rn], false);
                            }
                        }
                    }
                }
            }
            asm volatile("" ::: "memory");
        }

        if constexpr (PrefetchW) {
#pragma unroll
            for (unsigned i = 0; i < kWLoads; ++i) {
                w_cur[i] = w_nxt[i];
                p_cur[i] = p_nxt[i];
            }
#pragma unroll
            for (unsigned i = 0; i < kALoads; ++i) {
                a_cur0[i] = a_nxt0[i];
                a_cur1[i] = a_nxt1[i];
            }
        }
#pragma unroll
        for (unsigned i = 0; i < kWLoads; ++i) {
            w_ptr[i] += 32u * kWG;
            p_ptr[i] += kWG;
        }
#pragma unroll
        for (unsigned i = 0; i < kALoads; ++i) {
            a_ptr[i] += 128u;
        }
    }

    if (sub_id > 0u) {
        float *dst = reinterpret_cast<float *>(&w_lds[sub_id][0][0][0]) + wtid * (RegM * RegN);
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
            for (unsigned rn = 0; rn < RegN; ++rn)
                dst[rm * RegN + rn] = acc[rm][rn];
    }
    __syncthreads();
    if (sub_id == 0u) {
#pragma unroll
        for (unsigned w = 1; w < SplitG; ++w) {
            const float *src = reinterpret_cast<const float *>(&w_lds[w][0][0][0]) + wtid * (RegM * RegN);
#pragma unroll
            for (unsigned rm = 0; rm < RegM; ++rm)
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn)
                    acc[rm][rn] += src[rm * RegN + rn];
        }
#pragma unroll
        for (unsigned rm = 0; rm < RegM; ++rm) {
            unsigned gm = tm * RegM + rm;
            if (gm < m) {
#pragma unroll
                for (unsigned rn = 0; rn < RegN; ++rn) {
                    unsigned gn = n_base + tn * RegN + rn;
                    if (gn < n) {
                        size_t idx = size_t(gm) * stride_out + gn;
                        if constexpr (OutBf16)
                            static_cast<uint16_t *>(out)[idx] = f32_to_bf16_rtne(acc[rm][rn]);
                        else
                            static_cast<float *>(out)[idx] = acc[rm][rn];
                    }
                }
            }
        }
    }
}

template <bool OutBf16, unsigned Rows = 1, bool FastF16Dequant = false>
inline void launch_w4a16_projection(hipStream_t stream, const uint32_t *codes, const Params *params,
                                    const uint16_t *x_bf16, unsigned stride_x, unsigned m,
                                    unsigned n, unsigned k, void *out, unsigned stride_out) {
    unsigned groups = k / 256;
    if constexpr (Rows == kProjectionRows) {
        if (m > 0u && m <= 16u && (n % 32u) == 0u && (k % 256u) == 0u) {
            if (m <= 4u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_splitg_fdot2<4, 32, 1, 2, 4, 4, OutBf16, true, FastF16Dequant>),
                                   dim3(n / 32u), dim3(256), 0, stream, codes, params, x_bf16,
                                   stride_x, m, n, groups, out, stride_out);
            } else if (m <= 8u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_splitg_fdot2<8, 32, 1, 4, 4, 2, OutBf16, true, FastF16Dequant>),
                                   dim3(n / 32u), dim3(256), 0, stream, codes, params, x_bf16,
                                   stride_x, m, n, groups, out, stride_out);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_splitg_fdot2<16, 32, 2, 4, 4, 2, OutBf16, true, FastF16Dequant>),
                                   dim3(n / 32u), dim3(256), 0, stream, codes, params, x_bf16,
                                   stride_x, m, n, groups, out, stride_out);
            }
            return;
        }
    }
    dim3 block(256);
    if (m <= 1) {
        constexpr unsigned rows_per_blk = 64;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_gemm_small_m<1, 1, 4, OutBf16, Rows>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, m), block, 0, stream, codes,
                           params, x_bf16, stride_x, m, n, groups, out, stride_out);
    } else if (m <= 4) {
        constexpr unsigned rows_per_blk = 64;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_gemm_small_m<4, 4, 4, OutBf16, Rows>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 3) / 4), block, 0,
                           stream, codes, params, x_bf16, stride_x, m, n, groups, out, stride_out);
    } else if (m <= 8) {
        constexpr unsigned rows_per_blk = 64;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_gemm_small_m<8, 8, 4, OutBf16, Rows>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 7) / 8), block, 0,
                           stream, codes, params, x_bf16, stride_x, m, n, groups, out, stride_out);
    } else {
        constexpr unsigned rows_per_blk = 32;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w4a16_gemm_small_m<16, 16, 2, OutBf16, Rows>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 15) / 16), block, 0,
                           stream, codes, params, x_bf16, stride_x, m, n, groups, out, stride_out);
    }
}

// BF16 linear projection (y = x @ W.T) for assistant conv kernel_projection [1664, 6656] and
// selector hidden_projection [256, 6656]. K must be a multiple of 256.
template <int TileM, int MSub, int RowTile, bool OutBf16>
__launch_bounds__(256)
__global__ void bf16_gemm_small_m(const uint16_t *w_bf16, const uint16_t *x_bf16,
                                   unsigned stride_x, unsigned m, unsigned n, unsigned k,
                                   void *out, unsigned stride_out) {
    static_assert(TileM == 1 || TileM == 4 || TileM == 8 || TileM == 16);
    static_assert(TileM % MSub == 0);
    static_assert(MSub == 1 || MSub == 4 || MSub == 8 || MSub == 16);
    static_assert(RowTile >= 1 && RowTile <= 4);

    constexpr int MG = TileM / MSub;
    constexpr int ThreadsPerMG = 256 / MG;
    constexpr int SlotsPerMG = ThreadsPerMG / 32;
    constexpr int Pairs = (TileM + 1) / 2;
    constexpr int SubPairs = (MSub + 1) / 2;
    constexpr int LdsStride = (Pairs == 1) ? 1 : (Pairs == 2) ? 2 : (Pairs == 4) ? 6 : 10;

    int tid = threadIdx.x;
    int m_gid = tid / ThreadsPerMG;
    int local_tid = tid - m_gid * ThreadsPerMG;
    int lane = local_tid & 31;  // 0..31 -> owns 8 BF16 weights (`uint4`) per 256-group
    int slot = local_tid >> 5;
    unsigned row_base = blockIdx.x * unsigned(SlotsPerMG * RowTile) + unsigned(slot * RowTile);
    unsigned m_base = blockIdx.y * unsigned(TileM);
    unsigned m_count = (m_base < m) ? min(unsigned(TileM), m - m_base) : 0u;
    int tm_base = m_gid * MSub;

    __shared__ uint32_t x2_lds[8][32][LdsStride];

    float acc[RowTile][MSub];
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
#pragma unroll
        for (int tm = 0; tm < MSub; ++tm)
            acc[r][tm] = 0.0f;
    }

    int c8_w = tid & 7;
    int l32_w = tid >> 3;
    unsigned groups = k / 256;
    for (unsigned g = 0; g < groups; ++g) {
        size_t col_global = size_t(g) * 256 + unsigned(tid);
        if constexpr (TileM == 1) {
            uint16_t b0 = (0u < m_count) ? x_bf16[size_t(m_base) * stride_x + col_global] : 0u;
            x2_lds[c8_w][l32_w][0] = uint32_t(b0);
        } else {
#pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                unsigned tm0 = unsigned(p * 2);
                unsigned tm1 = tm0 + 1u;
                uint16_t b0 = (tm0 < m_count)
                                  ? x_bf16[size_t(m_base + tm0) * stride_x + col_global]
                                  : 0u;
                uint16_t b1 = (tm1 < m_count)
                                  ? x_bf16[size_t(m_base + tm1) * stride_x + col_global]
                                  : 0u;
                x2_lds[c8_w][l32_w][p] = uint32_t(b0) | (uint32_t(b1) << 16);
            }
        }
        __syncthreads();

        uint4 w4[RowTile];
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
            unsigned row = row_base + unsigned(r);
            if (row < n) {
                w4[r] = *reinterpret_cast<const uint4 *>(w_bf16 + size_t(row) * k + g * 256 +
                                                         lane * 8);
            } else {
                w4[r] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

#pragma clang loop unroll(disable)
        for (int c8 = 0; c8 < 8; ++c8) {
            float xv[MSub];
            if constexpr (MSub == 1) {
                uint32_t packed = x2_lds[c8][lane][0];
                xv[0] = __uint_as_float(packed << 16);
            } else {
                const uint32_t *xp = &x2_lds[c8][lane][tm_base >> 1];
#pragma unroll
                for (int p = 0; p < SubPairs; p += 2) {
                    uint2 p2 = *reinterpret_cast<const uint2 *>(xp + p);
                    xv[p * 2 + 0] = __uint_as_float(p2.x << 16);
                    xv[p * 2 + 1] = __uint_as_float(p2.x & 0xffff0000u);
                    xv[p * 2 + 2] = __uint_as_float(p2.y << 16);
                    xv[p * 2 + 3] = __uint_as_float(p2.y & 0xffff0000u);
                }
            }
            int wd = c8 >> 1;
            int odd = c8 & 1;
#pragma unroll
            for (int r = 0; r < RowTile; ++r) {
                uint32_t raw_w = (wd == 0) ? w4[r].x
                                 : (wd == 1) ? w4[r].y
                                 : (wd == 2) ? w4[r].z
                                             : w4[r].w;
                float wt = odd ? __uint_as_float(raw_w & 0xffff0000u)
                               : __uint_as_float(raw_w << 16);
#pragma unroll
                for (int tm = 0; tm < MSub; ++tm)
                    acc[r][tm] = fmaf(wt, xv[tm], acc[r][tm]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
        unsigned row = row_base + unsigned(r);
        if (row < n) {
#pragma unroll
            for (int tm = 0; tm < MSub; ++tm) {
                unsigned tok_local = unsigned(tm_base + tm);
                if (tok_local < m_count) {
                    float val = acc[r][tm];
                    for (int d = 16; d; d >>= 1)
                        val += __shfl_down(val, d, 32);
                    if (lane == 0) {
                        size_t out_idx = size_t(m_base + tok_local) * stride_out + row;
                        if constexpr (OutBf16) {
                            static_cast<uint16_t *>(out)[out_idx] = f32_to_bf16_rtne(val);
                        } else {
                            static_cast<float *>(out)[out_idx] = val;
                        }
                    }
                }
            }
        }
    }
}

// Direct BF16 -> fdot2 linear projection for small M <= 16 (conv_proj & sel_proj).
// 32 lanes/row load coalesced uint4 (8 BF16 = 4 F16x2), accumulate via v_dot2_f32_f16.
template <unsigned MaxM, unsigned Block, int MinBlocks, bool OutBf16, bool RuntimeM>
__global__ __launch_bounds__(Block, MinBlocks)
void bf16_direct_fdot2(const uint16_t *__restrict__ w_bf16, const uint16_t *__restrict__ x_bf16,
                       unsigned stride_x, unsigned m, unsigned n, unsigned k,
                       void *__restrict__ out, unsigned stride_out) {
    constexpr unsigned kLanes = 32u;
    constexpr unsigned kRowsPerBlock = Block / kLanes;
    unsigned lane = threadIdx.x & (kLanes - 1u);
    unsigned rib = threadIdx.x / kLanes;
    unsigned row = blockIdx.x * kRowsPerBlock + rib;
    bool valid = row < n;

    __shared__ __align__(16) F16x2 a_lds[MaxM][128];

    float acc[MaxM];
#pragma unroll
    for (unsigned t = 0; t < MaxM; ++t)
        acc[t] = 0.0f;

    unsigned groups = k / 256u;
    unsigned s_x32 = stride_x >> 1;
    unsigned k32 = k >> 1;
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w_bf16) + size_t(row) * k32 + lane * 4u;
    unsigned active_m = RuntimeM ? m : MaxM;

    for (unsigned g = 0; g < groups; ++g) {
        unsigned total_p = active_m * 128u;
        const uint32_t *x32 = reinterpret_cast<const uint32_t *>(x_bf16 + g * 256u);
        for (unsigned idx = threadIdx.x; idx < total_p; idx += Block) {
            unsigned tok = idx >> 7;
            unsigned c2 = idx & 127u;
            a_lds[tok][c2] = pk_bf16_to_f16x2(x32[size_t(tok) * s_x32 + c2]);
        }
        __syncthreads();

        if (valid) {
            uint4 w4 = *reinterpret_cast<const uint4 *>(__builtin_assume_aligned(w32, 16));
            F16x2 wh[4] = {
                pk_bf16_to_f16x2(w4.x),
                pk_bf16_to_f16x2(w4.y),
                pk_bf16_to_f16x2(w4.z),
                pk_bf16_to_f16x2(w4.w),
            };
#pragma unroll
            for (unsigned t = 0; t < MaxM; ++t) {
                if (!RuntimeM || t < active_m) {
                    uint4 v = *reinterpret_cast<const uint4 *>(&a_lds[t][lane * 4u]);
                    uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        F16x2 xh;
                        __builtin_memcpy(&xh, &vv[j], 4);
                        acc[t] = __builtin_amdgcn_fdot2(wh[j], xh, acc[t], false);
                    }
                }
            }
        }
        __syncthreads();
        w32 += 128u;
    }

    if (valid) {
#pragma unroll
        for (unsigned t = 0; t < MaxM; ++t) {
            if (!RuntimeM || t < active_m) {
                float v = acc[t];
                for (int d = 16; d > 0; d >>= 1)
                    v += __shfl_down(v, d, 32);
                if (lane == 0u) {
                    size_t idx = size_t(t) * stride_out + row;
                    if constexpr (OutBf16)
                        static_cast<uint16_t *>(out)[idx] = f32_to_bf16_rtne(v);
                    else
                        static_cast<float *>(out)[idx] = v;
                }
            }
        }
    }
}

template <bool OutBf16>
inline void launch_bf16_linear(hipStream_t stream, const uint16_t *w_bf16, const uint16_t *x_bf16,
                               unsigned stride_x, unsigned m, unsigned n, unsigned k, void *out,
                               unsigned stride_out) {
    if (m > 0u && m <= 16u && (k % 256u) == 0u) {
        constexpr unsigned rows_per_blk = 256u / 32u;
        dim3 grid((n + rows_per_blk - 1u) / rows_per_blk);
        dim3 block(256);
        if (m <= 4u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_direct_fdot2<4, 256, 2, OutBf16, true>), grid,
                               block, 0, stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
        } else if (m <= 8u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_direct_fdot2<8, 256, 2, OutBf16, true>), grid,
                               block, 0, stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_direct_fdot2<16, 256, 2, OutBf16, true>), grid,
                               block, 0, stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
        }
        return;
    }
    dim3 block(256);
    if (m <= 1) {
        constexpr unsigned rows_per_blk = 32;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemm_small_m<1, 1, 4, OutBf16>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, m), block, 0, stream,
                           w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
    } else if (m <= 4) {
        constexpr unsigned rows_per_blk = 32;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemm_small_m<4, 4, 4, OutBf16>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 3) / 4), block, 0,
                           stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
    } else if (m <= 8) {
        constexpr unsigned rows_per_blk = 16;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemm_small_m<8, 4, 4, OutBf16>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 7) / 8), block, 0,
                           stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
    } else {
        constexpr unsigned rows_per_blk = 8;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemm_small_m<16, 4, 4, OutBf16>),
                           dim3((n + rows_per_blk - 1) / rows_per_blk, (m + 15) / 16), block, 0,
                           stream, w_bf16, x_bf16, stride_x, m, n, k, out, stride_out);
    }
}

#endif // __HIPCC__

} // namespace muse

#pragma once
#include "catalog.hpp"
#include "gemm.hpp"
#include "plan.hpp"

#ifdef __HIPCC__
#include "device.hpp"
#include "gemv.hpp"
#endif

namespace muse {

enum class GemmKernel {
    GemvTuned,
    SmallM2Lds,
    SmallM4Lds,
    SmallM8Lds,
    Prefill8x16,
    Prefill8x64,
    Prefill16x16,
    Prefill16x32,
    Prefill16x64,
    Prefill32x64,
    Prefill64x64,
    Ref,
};

// Select the fastest zero-spill verified Grouped kernel for (m, n, k) based on MI50 benchmarks.
// Falls back cleanly to Ref for unknown shapes or invalid dimensions.
inline GemmKernel select_gemm_kernel(unsigned m, unsigned n, unsigned k) {
    if (m == 0 || n == 0 || k == 0 || (k % 256) != 0)
        return GemmKernel::Ref;
    if (!find_shape(1, n, k))
        return GemmKernel::Ref;

    if (m == 1)
        return GemmKernel::GemvTuned;
    if (m == 2)
        return GemmKernel::SmallM2Lds;
    if (m <= 4)
        return GemmKernel::SmallM4Lds;
    if (m <= 8)
        return (n >= 39936) ? GemmKernel::Prefill8x64 : GemmKernel::Prefill8x16;
    if (m <= 16) {
        if (n == 202048)
            return GemmKernel::Prefill16x64;
        if (n == 6656 && k == 19968)
            return GemmKernel::Prefill16x32;
        return GemmKernel::Prefill16x16;
    }
    if (m <= 32)
        return GemmKernel::Prefill32x64;
    return GemmKernel::Prefill64x64;
}

#ifdef __HIPCC__

template <unsigned Lanes, unsigned Groups>
__global__ void tiled_gemv_dev(const uint32_t *codes, const Params *params, const uint32_t *a,
                               const int32_t *sums, const float *sx, float *out) {
    constexpr unsigned subgroup = Lanes < 32 ? Lanes : 32;
    constexpr unsigned width = 32 / subgroup, step = Lanes / subgroup;
    static_assert(Groups % step == 0);
    unsigned lane = threadIdx.x % Lanes;
    unsigned row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    float total = 0;
#pragma clang loop unroll(disable)
    for (unsigned g = 0; g < Groups; g += step) {
        unsigned group = g + lane / subgroup;
        unsigned word = g * 32 + lane * width;
        int dot = packed_dot<Lanes>(codes + row * Groups * 32 + word, a + 2 * word);
        for (unsigned d = subgroup / 2; d; d /= 2)
            dot += __shfl_down(dot, d, subgroup);
        auto p = params[row * Groups + group];
        float value = (dot + sums[group] * float(p.offset)) * float(p.scale);
        float second = 0;
        if constexpr (step == 2)
            second = __shfl(value, 32, 64);
        if (!lane) {
            total += value;
            if constexpr (step == 2)
                total += second;
        }
    }
    if (!lane)
        out[row] = total * (*sx);
}

constexpr unsigned kPaddedVocab = (vocab + kProjectionRows - 1) / kProjectionRows * kProjectionRows;
static_assert(vocab % 64 == 0); // All output tiles divide 64, even for the last half-panel.

// Repack after upload verification. Scratch holds complete 128-row tiles.
constexpr size_t kRepackBytes = 16u << 20;
__global__ void repack_tiles(const uint4 *codes, const Params *params, uint4 *packed_codes,
                             Params *packed_params, unsigned groups) {
    // Eight 16-byte loads per 256-weight group. Each block owns 32 groups.
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = t / 8;
    unsigned j = weight_group<kProjectionRows>(i / groups, groups, i % groups);
    packed_codes[j * 8 + t % 8] = codes[t];
    if (t % 8 == 0)
        packed_params[j] = params[i];
}

inline void repack_projection(hipStream_t stream, void *codes, void *params, unsigned n, unsigned k,
                              void *scratch) {
    if (n % kProjectionRows || !find_shape(1, n == kPaddedVocab ? vocab : n, k))
        throw std::invalid_argument("unsupported projection layout");
    const unsigned groups = k / 256;
    const unsigned per_tile = kProjectionRows * groups;
    const unsigned batch = kRepackBytes / (per_tile * (128 + sizeof(Params)));
    auto *dst = static_cast<uint4 *>(codes);
    auto *meta = static_cast<Params *>(params);
    auto *tmp = static_cast<uint4 *>(scratch);
    for (unsigned left = n / kProjectionRows; left;) {
        unsigned tiles = left < batch ? left : batch;
        unsigned count = tiles * per_tile;
        auto *tmp_meta = reinterpret_cast<Params *>(tmp + 8 * count);
        hipLaunchKernelGGL(repack_tiles, count / 32, 256, 0, stream, dst, meta, tmp, tmp_meta, groups);
        HIP(hipGetLastError());
        HIP(hipMemcpyAsync(dst, tmp, count * 128, hipMemcpyDeviceToDevice, stream));
        HIP(hipMemcpyAsync(meta, tmp_meta, count * sizeof(Params), hipMemcpyDeviceToDevice, stream));
        dst += count * 8;
        meta += count;
        left -= tiles;
    }
}

// Keep grid sizing and row ownership in sync for the short O projection.
template <unsigned M>
inline constexpr unsigned kOutGroupStep =
#ifdef MUSE_BENCH_OUT_SINGLE
    M == 1 ? 1 : 2;
#else
    2;
#endif

// Eight lanes consume one group. DPP row shifts stay within each
// 16-lane row. Reuse the weights and metadata across up to four
// tokens while keeping independent FP32 accumulators in group order.
template <unsigned Groups, unsigned M>
__global__ void interleaved_gemv(const uint32_t *__restrict__ codes, const Params *__restrict__ params,
                                 const uint32_t *__restrict__ a, const int32_t *__restrict__ sums,
                                 const float *__restrict__ sx, float *__restrict__ out,
                                 unsigned stride_a, unsigned stride_s, unsigned stride_out) {
    static_assert(M >= 1 && M <= 4);
    // The short O projection needs more waves in flight. Pair two
    // groups per row, but accumulate their FP32 results in original order.
    constexpr unsigned step = Groups == 16 ? kOutGroupStep<M> : 1;
    constexpr unsigned block = Groups == 16 ? 64 : 128;
    unsigned lane = threadIdx.x % 8;
    unsigned part = threadIdx.x / 8 % step;
    unsigned row = (blockIdx.x * block + threadIdx.x) / (8 * step);
    float total[M] = {};
// Benchmark paired group loads without changing the FP32 accumulation order.
#ifdef MUSE_BENCH_DECODE_PAIR
#pragma clang loop unroll_count(M == 1 && Groups != 16 ? 2 : 1)
#else
#pragma clang loop unroll(disable)
#endif
    for (unsigned g = part; g < Groups; g += step) {
        unsigned i = weight_group<kProjectionRows>(row, Groups, g);
        auto p = params[i];
#pragma unroll
        for (unsigned t = 0; t < M; ++t) {
            uint32_t x[8];
            __builtin_memcpy(x, __builtin_assume_aligned(a + t * stride_a + g * 64 + lane * 8, 16),
                             sizeof(x));
            int dot = packed_dot<8>(codes + i * 32 + lane * 4, x);
            dot += __builtin_amdgcn_mov_dpp(dot, 0x104, 15, 15, 0);
            dot += __builtin_amdgcn_mov_dpp(dot, 0x102, 15, 15, 0);
            dot += __builtin_amdgcn_mov_dpp(dot, 0x101, 15, 15, 0);
            float value = (dot + sums[t * stride_s + g] * float(p.offset)) * float(p.scale);
            total[t] += value;
            if constexpr (step == 2)
                total[t] +=
                    __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x108, 15, 15, 0));
        }
    }
    if (!lane && !part) {
#pragma unroll
        for (unsigned t = 0; t < M; ++t)
            out[t * stride_out + row] = total[t] * sx[t];
    }
}

// Only full 64-row tiles of the target's aligned interleaved FFN projection.
// A8 must still see the peak over the whole row, across all 624 column tiles.
inline void launch_gate_swiglu(hipStream_t stream, const uint32_t *codes, const Params *params,
                               const uint32_t *a, const int32_t *sums, const float *sx,
                               unsigned m, float *z) {
    constexpr unsigned n = 39936, k = 6656;
    auto kernel = gemm_prefill<64, 64, 4, 4, kProjectionRows, true, true, true, false, false, true>;
    hipLaunchKernelGGL(kernel, dim3(m / 64, n / 64), 256, 0, stream, codes, params, a, k / 4,
                       sums, k / 256, sx, m, n, k / 256, z, n / 2);
}

template <unsigned Rows = 1>
inline void launch_projection(hipStream_t stream, const uint32_t *codes, const Params *params,
                              const uint32_t *a, unsigned stride_a_words, const int32_t *sums,
                              unsigned stride_sums, const float *sx, unsigned m, unsigned n, unsigned k,
                              float *out, unsigned stride_out) {
    unsigned groups = k / 256;
    GemmKernel sel = select_gemm_kernel(m, n, k);
    static_assert(Rows == 1 || Rows == kProjectionRows);
    if constexpr (Rows == kProjectionRows) {
        if ((n % Rows && n != vocab) || sel == GemmKernel::Ref)
            throw std::invalid_argument("unsupported interleaved projection");
        // All real widths are multiples of 64. Only A can be misaligned.
        const bool aligned =
            stride_a_words % 4 == 0 && reinterpret_cast<uintptr_t>(a) % alignof(uint4) == 0;
        if (aligned) {
            auto tile = [&]<unsigned M, unsigned N, unsigned RM, unsigned RN, bool Full = false>(
                            unsigned rows) {
                static_assert(64 % N == 0);
                constexpr bool reuse = M == 64 && N == 64;
                dim3 grid = reuse ? dim3((rows + M - 1) / M, n / N) : dim3(n / N, (rows + M - 1) / M);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<M, N, RM, RN, Rows, true, Full, reuse>),
                                   grid, dim3((M / RM) * (N / RN)), 0,
                                   stream, codes, params, a, stride_a_words, sums, stride_sums, sx,
                                   rows, n, groups, out, stride_out);
            };
            auto advance = [&](unsigned rows) {
                m -= rows;
                a += size_t(rows) * stride_a_words;
                sums += size_t(rows) * stride_sums;
                sx += rows;
                out += size_t(rows) * stride_out;
            };
            // Up to half a tile is cheaper to run separately. Larger
            // tails share the launch with all preceding full tiles.
            if (m >= 64 && m % 64 <= 32) {
                unsigned prefix = m - m % 64;
#ifdef MUSE_BENCH_NEXT_GROUP
                // P18 screening build only. Cover aligned FFN projections.
                if ((n == 39936 && k == 6656) || (n == 6656 && k == 19968)) {
                    auto kernel = gemm_prefill<64, 64, 4, 4, Rows, true, true, true,
                                               false, false, false, true, 2>;
                    hipLaunchKernelGGL(kernel, dim3(prefix / 64, n / 64), 256, 0, stream,
                                       codes, params, a, stride_a_words, sums, stride_sums, sx,
                                       prefix, n, groups, out, stride_out);
                } else
#endif
                    tile.template operator()<64, 64, 4, 4, true>(prefix);
                if (prefix == m)
                    return;
                advance(prefix);
            }
            // Immediately above 16 rows, a 16-row tile plus GEMV costs
            // less than a mostly empty 32-row tile.
            if (m == 17 || m == 18) {
                tile.template operator()<16, 32, 2, 4>(16);
                advance(16);
            }
            auto vectors = [&]<unsigned M>() {
                auto kernel = groups == 16   ? interleaved_gemv<16, M>
                              : groups == 26 ? interleaved_gemv<26, M>
                                             : interleaved_gemv<78, M>;
                hipLaunchKernelGGL(kernel, dim3(n / (groups == 16 ? 8 / kOutGroupStep<M> : 16)),
                                   dim3(groups == 16 ? 64 : 128), 0, stream, codes, params, a, sums, sx,
                                   out, stride_a_words, stride_sums, stride_out);
            };
            if (m == 1)
                vectors.template operator()<1>();
            else if (m == 2)
                vectors.template operator()<2>();
            else if (m == 3)
                vectors.template operator()<3>();
            else if (m == 4) {
                if ((n % 32u) == 0u) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(
                            gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true, SplitGLinearStore, true>),
                        dim3(n / 32u), dim3(256), 0, stream, codes, params, a, stride_a_words, sums,
                        stride_sums, sx, m, n, groups, out, stride_out);
                } else {
                    vectors.template operator()<4>();
                }
            } else if (m <= 8) {
                if ((n % 32u) == 0u) {
                    // In-block Split-K=4 keeps VGPR <= 51 (16 waves/CU) and bit-exact FP32 order.
                    if (groups == 16u || (groups == 26u && n >= 39936u))
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true>),
                            dim3(n / 32u), dim3(256), 0, stream, codes, params, a, stride_a_words,
                            sums, stride_sums, sx, m, n, groups, out, stride_out);
                    else
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false>),
                            dim3(n / 32u), dim3(256), 0, stream, codes, params, a, stride_a_words,
                            sums, stride_sums, sx, m, n, groups, out, stride_out);
                } else {
                    tile.template operator()<8, 16, 1, 2>(m);
                }
            } else if (m <= 16) {
                if ((n % 32u) == 0u) {
                    // gate_up wins with 2-barrier prefetch; qkvg/o/down win with 1-barrier double-buffered red_lds.
                    if (groups == 26u && n >= 39936u)
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true>),
                            dim3(n / 32u), dim3(128), 0, stream, codes, params, a, stride_a_words,
                            sums, stride_sums, sx, m, n, groups, out, stride_out);
                    else
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true,
                                                               SplitGLinearStore, true>),
                            dim3(n / 32u), dim3(128), 0, stream, codes, params, a, stride_a_words,
                            sums, stride_sums, sx, m, n, groups, out, stride_out);
                } else {
                    tile.template operator()<16, 32, 2, 4>(m);
                }
            } else if (m <= 32)
                tile.template operator()<32, 64, 4, 4>(m);
            else
                tile.template operator()<64, 64, 4, 4>(m);
            return;
        }
        // The row-major GEMV below cannot consume repacked weights.
        if (m == 1)
            sel = GemmKernel::SmallM2Lds;
    }
    switch (sel) {
    case GemmKernel::GemvTuned:
        if (k == 4096) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<64, 16>), dim3(n / 2), dim3(128), 0,
                               stream, codes, params, a, sums, sx, out);
            return;
        }
        if (k == 6656) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<8, 26>), dim3(n / 16), dim3(128), 0,
                               stream, codes, params, a, sums, sx, out);
            return;
        }
        if (k == 19968) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<16, 78>), dim3(n / 8), dim3(128), 0,
                               stream, codes, params, a, sums, sx, out);
            return;
        }
        break;
    case GemmKernel::SmallM2Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<2, true, Rows>), dim3((n + 3) / 4, (m + 1) / 2),
                           dim3(128), 0, stream, codes, params, a, stride_a_words, sums, stride_sums,
                           sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::SmallM4Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<4, true, Rows>), dim3((n + 3) / 4, (m + 3) / 4),
                           dim3(128), 0, stream, codes, params, a, stride_a_words, sums, stride_sums,
                           sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::SmallM8Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<8, true, Rows>), dim3((n + 3) / 4, (m + 7) / 8),
                           dim3(128), 0, stream, codes, params, a, stride_a_words, sums, stride_sums,
                           sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill8x16:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<8, 16, 1, 2, Rows>),
                           dim3((n + 15) / 16, (m + 7) / 8), dim3(64), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill8x64:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<8, 64, 2, 4, Rows>),
                           dim3((n + 63) / 64, (m + 7) / 8), dim3(64), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill16x16:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 16, 2, 2, Rows>),
                           dim3((n + 15) / 16, (m + 15) / 16), dim3(64), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill16x32:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 32, 2, 4, Rows>),
                           dim3((n + 31) / 32, (m + 15) / 16), dim3(64), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill16x64:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 64, 4, 4, Rows>),
                           dim3((n + 63) / 64, (m + 15) / 16), dim3(64), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill32x64:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<32, 64, 4, 4, Rows>),
                           dim3((n + 63) / 64, (m + 31) / 32), dim3(128), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill64x64:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<64, 64, 4, 4, Rows>),
                           dim3((n + 63) / 64, (m + 63) / 64), dim3(256), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Ref:
        break;
    }
    hipLaunchKernelGGL(gemm_ref, dim3((n + 3) / 4, m), dim3(128), 0, stream, codes, params, a,
                       stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
}

#endif // __HIPCC__

} // namespace muse

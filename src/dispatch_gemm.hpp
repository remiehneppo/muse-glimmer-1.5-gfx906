#pragma once
#include "gemm.hpp"
#include "plan.hpp"
#include "w4_layout.hpp"
#include <array>

#ifdef __HIPCC__
#include "device.hpp"
#endif

namespace muse {

enum class ProjectionOp {
    Ref,
    InterleavedGemv,
    SplitGSmallM4_1Bar,
    SplitGSmallM8_Pf,
    SplitGSmallM8_NoPf,
    SplitGSmallM16_2Bar,
    SplitGSmallM16_1Bar,
    SmallM2Lds,
    SmallM4Lds,
    Prefill8x16,
    Prefill8x64,
    Prefill16x16,
    Prefill16x32,
    Prefill16x64,
    Prefill32x64,
    Prefill64x64,
    Prefill64x64Full,
};

struct ProjectionSegment {
    ProjectionOp op = ProjectionOp::Ref;
    unsigned row_offset = 0;
    unsigned rows = 0;
    bool weight_first = false;
    bool operator==(const ProjectionSegment &) const = default;
};

struct ProjectionPlan {
    bool valid = false;
    unsigned count = 0;
    std::array<ProjectionSegment, 3> segments{};
};

// Host-testable dispatch planner driving launch_projection<Rows> directly.
// Models both repacked aligned (Rows == kProjectionRows) and fallback/row-major paths.
constexpr ProjectionPlan plan_projection(unsigned m, unsigned n, unsigned k,
                                         unsigned rows_layout = kProjectionRows,
                                         bool aligned_a = true) {
    ProjectionPlan plan{};
    auto push = [&](ProjectionOp op, unsigned offset, unsigned rows, bool weight_first) {
        plan.segments[plan.count++] = ProjectionSegment{op, offset, rows, weight_first};
    };

    if (m == 0 || n == 0 || k == 0 || (k % 256u) != 0u || !find_shape(n, k)) {
        push(ProjectionOp::Ref, 0, m, false);
        return plan;
    }

    if (rows_layout == kProjectionRows) {
        if ((n % kProjectionRows) != 0u && n != vocab) {
            push(ProjectionOp::Ref, 0, m, false);
            return plan;
        }
        plan.valid = true;
        if (aligned_a) {
            const unsigned groups = k / 256u;
            unsigned off = 0;
            unsigned rem = m;
            // Up to half a tile is cheaper to run separately. Larger tails share the launch.
            if (rem >= 64u && (rem % 64u) <= 32u) {
                const unsigned prefix = rem - (rem % 64u);
                push(ProjectionOp::Prefill64x64Full, off, prefix, true);
                off += prefix;
                rem -= prefix;
                if (rem == 0u)
                    return plan;
            }
            // Immediately above 16 rows, a 16-row tile plus GEMV costs less than a 32-row tile.
            if (rem == 17u || rem == 18u) {
                push(ProjectionOp::Prefill16x32, off, 16u, true);
                off += 16u;
                rem -= 16u;
            }
            if (rem <= 3u) {
                push(ProjectionOp::InterleavedGemv, off, rem, true);
            } else if (rem == 4u) {
                push((n % 32u) == 0u ? ProjectionOp::SplitGSmallM4_1Bar
                                     : ProjectionOp::InterleavedGemv,
                     off, rem, true);
            } else if (rem <= 8u) {
                if ((n % 32u) == 0u) {
                    const bool pf = (groups == 16u || (groups == 26u && n >= 39936u));
                    push(pf ? ProjectionOp::SplitGSmallM8_Pf : ProjectionOp::SplitGSmallM8_NoPf,
                         off, rem, true);
                } else {
                    push(ProjectionOp::Prefill8x16, off, rem, true);
                }
            } else if (rem <= 16u) {
                if ((n % 32u) == 0u) {
                    const bool two_bar = (groups == 26u && n >= 39936u);
                    push(two_bar ? ProjectionOp::SplitGSmallM16_2Bar
                                 : ProjectionOp::SplitGSmallM16_1Bar,
                         off, rem, true);
                } else {
                    push(ProjectionOp::Prefill16x32, off, rem, true);
                }
            } else if (rem <= 32u) {
                push(ProjectionOp::Prefill32x64, off, rem, true);
            } else {
                push(ProjectionOp::Prefill64x64, off, rem, true);
            }
            return plan;
        }
    } else {
        plan.valid = true;
    }

    // Fallback path: row-major layout (Rows == 1) or unaligned repacked activation pointer.
    if (m <= 2u)
        push(ProjectionOp::SmallM2Lds, 0, m, false);
    else if (m <= 4u)
        push(ProjectionOp::SmallM4Lds, 0, m, false);
    else if (m <= 8u)
        push(n >= 39936u ? ProjectionOp::Prefill8x64 : ProjectionOp::Prefill8x16, 0, m, false);
    else if (m <= 16u)
        push(n == 202048u                 ? ProjectionOp::Prefill16x64
             : (n == 6656u && k == 19968u) ? ProjectionOp::Prefill16x32
                                           : ProjectionOp::Prefill16x16,
             0, m, false);
    else if (m <= 32u)
        push(ProjectionOp::Prefill32x64, 0, m, false);
    else
        push(ProjectionOp::Prefill64x64, 0, m, false);
    return plan;
}

#ifdef __HIPCC__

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
            dot += __builtin_amdgcn_mov_dpp(dot, 0x104, 15, 15, true);
            dot += __builtin_amdgcn_mov_dpp(dot, 0x102, 15, 15, true);
            dot += __builtin_amdgcn_mov_dpp(dot, 0x101, 15, 15, true);
            float value = (dot + sums[t * stride_s + g] * float(p.offset)) * float(p.scale);
            total[t] += value;
            if constexpr (step == 2)
                total[t] +=
                    __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x108, 15, 15, true));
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
    if (m == 0u || (m % 64u) != 0u)
        throw std::invalid_argument("launch_gate_swiglu requires positive multiple of 64 rows");
    if ((reinterpret_cast<uintptr_t>(a) % alignof(uint4)) != 0u)
        throw std::invalid_argument("launch_gate_swiglu requires 16-byte aligned activation pointer");
    auto kernel = gemm_prefill<64, 64, 4, 4, kProjectionRows, true, true, true, false, false, true>;
    hipLaunchKernelGGL(kernel, dim3(m / 64, n / 64), 256, 0, stream, codes, params, a, k / 4,
                       sums, k / 256, sx, m, n, k / 256, z, n / 2);
}

template <unsigned Rows = 1>
inline void launch_projection(hipStream_t stream, const uint32_t *codes, const Params *params,
                              const uint32_t *a, unsigned stride_a_words, const int32_t *sums,
                              unsigned stride_sums, const float *sx, unsigned m, unsigned n,
                              unsigned k, float *out, unsigned stride_out) {
    static_assert(Rows == 1 || Rows == kProjectionRows);
    if (m == 0u || n == 0u || k == 0u || (k % 256u) != 0u)
        throw std::invalid_argument("launch_projection requires positive dims and k % 256 == 0");
    const unsigned groups = k / 256u;
    const bool aligned =
        (stride_a_words % 4u) == 0u && (reinterpret_cast<uintptr_t>(a) % alignof(uint4)) == 0u;
    const ProjectionPlan plan = plan_projection(m, n, k, Rows, aligned);
    if constexpr (Rows == kProjectionRows) {
        if (!plan.valid)
            throw std::invalid_argument("unsupported interleaved projection");
    }

    auto launch_tile = [&]<unsigned M, unsigned N, unsigned RM, unsigned RN, bool Aligned = false,
                           bool Full = false>(
                           unsigned rows, const uint32_t *a_p, const int32_t *sums_p,
                           const float *sx_p, float *out_p) {
        if constexpr (Aligned) {
            constexpr bool reuse = (M == 64 && N == 64);
            dim3 grid = reuse ? dim3((rows + M - 1) / M, n / N) : dim3(n / N, (rows + M - 1) / M);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemm_prefill<M, N, RM, RN, Rows, true, Full, reuse>), grid,
                dim3((M / RM) * (N / RN)), 0, stream, codes, params, a_p, stride_a_words, sums_p,
                stride_sums, sx_p, rows, n, groups, out_p, stride_out);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<M, N, RM, RN, Rows>),
                               dim3((n + N - 1) / N, (rows + M - 1) / M),
                               dim3((M / RM) * (N / RN)), 0, stream, codes, params, a_p,
                               stride_a_words, sums_p, stride_sums, sx_p, rows, n, groups, out_p,
                               stride_out);
        }
    };

    auto launch_vectors = [&]<unsigned M>(const uint32_t *a_p, const int32_t *sums_p,
                                          const float *sx_p, float *out_p) {
        auto kernel = groups == 16u   ? interleaved_gemv<16, M>
                      : groups == 26u ? interleaved_gemv<26, M>
                                      : interleaved_gemv<78, M>;
        hipLaunchKernelGGL(kernel, dim3(n / (groups == 16u ? 8u / kOutGroupStep<M> : 16u)),
                           dim3(groups == 16u ? 64u : 128u), 0, stream, codes, params, a_p, sums_p,
                           sx_p, out_p, stride_a_words, stride_sums, stride_out);
    };

    for (unsigned s = 0; s < plan.count; ++s) {
        const auto &seg = plan.segments[s];
        const uint32_t *a_p = a + size_t(seg.row_offset) * stride_a_words;
        const int32_t *sums_p = sums + size_t(seg.row_offset) * stride_sums;
        const float *sx_p = sx + seg.row_offset;
        float *out_p = out + size_t(seg.row_offset) * stride_out;
        const unsigned rows = seg.rows;

        switch (seg.op) {
        case ProjectionOp::InterleavedGemv:
            if constexpr (Rows == kProjectionRows) {
                if (rows == 1u)
                    launch_vectors.template operator()<1>(a_p, sums_p, sx_p, out_p);
                else if (rows == 2u)
                    launch_vectors.template operator()<2>(a_p, sums_p, sx_p, out_p);
                else if (rows == 3u)
                    launch_vectors.template operator()<3>(a_p, sums_p, sx_p, out_p);
                else
                    launch_vectors.template operator()<4>(a_p, sums_p, sx_p, out_p);
            }
            break;
        case ProjectionOp::SplitGSmallM4_1Bar:
            if constexpr (Rows == kProjectionRows) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(
                        gemm_splitg_smallm<4, 32, 1, 2, 4, 2, 4, true, SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(256), 0, stream, codes, params, a_p, stride_a_words,
                    sums_p, stride_sums, sx_p, rows, n, groups, out_p, stride_out);
            }
            break;
        case ProjectionOp::SplitGSmallM8_Pf:
            if constexpr (Rows == kProjectionRows) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, true>),
                                   dim3(n / 32u), dim3(256), 0, stream, codes, params, a_p,
                                   stride_a_words, sums_p, stride_sums, sx_p, rows, n, groups,
                                   out_p, stride_out);
            }
            break;
        case ProjectionOp::SplitGSmallM8_NoPf:
            if constexpr (Rows == kProjectionRows) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_splitg_smallm<8, 32, 1, 4, 4, 2, 4, false>),
                                   dim3(n / 32u), dim3(256), 0, stream, codes, params, a_p,
                                   stride_a_words, sums_p, stride_sums, sx_p, rows, n, groups,
                                   out_p, stride_out);
            }
            break;
        case ProjectionOp::SplitGSmallM16_2Bar:
            if constexpr (Rows == kProjectionRows) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true>), dim3(n / 32u),
                    dim3(128), 0, stream, codes, params, a_p, stride_a_words, sums_p, stride_sums,
                    sx_p, rows, n, groups, out_p, stride_out);
            }
            break;
        case ProjectionOp::SplitGSmallM16_1Bar:
            if constexpr (Rows == kProjectionRows) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true,
                                                       SplitGLinearStore, true>),
                    dim3(n / 32u), dim3(128), 0, stream, codes, params, a_p, stride_a_words,
                    sums_p, stride_sums, sx_p, rows, n, groups, out_p, stride_out);
            }
            break;
        case ProjectionOp::SmallM2Lds:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<2, true, Rows>),
                               dim3((n + 3) / 4, (rows + 1) / 2), dim3(128), 0, stream, codes,
                               params, a_p, stride_a_words, sums_p, stride_sums, sx_p, rows, n,
                               groups, out_p, stride_out);
            break;
        case ProjectionOp::SmallM4Lds:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<4, true, Rows>),
                               dim3((n + 3) / 4, (rows + 3) / 4), dim3(128), 0, stream, codes,
                               params, a_p, stride_a_words, sums_p, stride_sums, sx_p, rows, n,
                               groups, out_p, stride_out);
            break;
        case ProjectionOp::Prefill8x16:
            launch_tile.template operator()<8, 16, 1, 2, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill8x64:
            launch_tile.template operator()<8, 64, 2, 4, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill16x16:
            launch_tile.template operator()<16, 16, 2, 2, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill16x32:
            if constexpr (Rows == kProjectionRows) {
                if (seg.weight_first) {
                    launch_tile.template operator()<16, 32, 2, 4, true>(rows, a_p, sums_p, sx_p,
                                                                         out_p);
                    break;
                }
            }
            launch_tile.template operator()<16, 32, 2, 4, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill16x64:
            launch_tile.template operator()<16, 64, 4, 4, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill32x64:
            if constexpr (Rows == kProjectionRows) {
                if (seg.weight_first) {
                    launch_tile.template operator()<32, 64, 4, 4, true>(rows, a_p, sums_p, sx_p,
                                                                         out_p);
                    break;
                }
            }
            launch_tile.template operator()<32, 64, 4, 4, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill64x64:
            if constexpr (Rows == kProjectionRows) {
                if (seg.weight_first) {
                    launch_tile.template operator()<64, 64, 4, 4, true>(rows, a_p, sums_p, sx_p,
                                                                         out_p);
                    break;
                }
            }
            launch_tile.template operator()<64, 64, 4, 4, false>(rows, a_p, sums_p, sx_p, out_p);
            break;
        case ProjectionOp::Prefill64x64Full:
            if constexpr (Rows == kProjectionRows) {
#ifdef MUSE_BENCH_NEXT_GROUP
                // P18 screening build only. Cover aligned FFN projections.
                if ((n == 39936 && k == 6656) || (n == 6656 && k == 19968)) {
                    auto kernel = gemm_prefill<64, 64, 4, 4, Rows, true, true, true,
                                               false, false, false, true, 2>;
                    hipLaunchKernelGGL(kernel, dim3(rows / 64, n / 64), 256, 0, stream, codes,
                                       params, a_p, stride_a_words, sums_p, stride_sums, sx_p,
                                       rows, n, groups, out_p, stride_out);
                    break;
                }
#endif
                launch_tile.template operator()<64, 64, 4, 4, true, true>(rows, a_p, sums_p, sx_p,
                                                                          out_p);
            }
            break;
        case ProjectionOp::Ref:
            hipLaunchKernelGGL(gemm_ref, dim3((n + 3) / 4, rows), dim3(128), 0, stream, codes,
                               params, a_p, stride_a_words, sums_p, stride_sums, sx_p, rows, n,
                               groups, out_p, stride_out);
            break;
        }
    }
}

#endif // __HIPCC__

} // namespace muse

#pragma once
#include "catalog.hpp"
#include "gemm.hpp"

#ifdef __HIPCC__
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

// Select the fastest zero-spill verified kernel for (mode, m, n, k) based on MI50 benchmarks.
// Falls back cleanly to Ref for unknown shapes or invalid dimensions.
inline GemmKernel select_gemm_kernel(Mode mode, unsigned m, unsigned n, unsigned k) {
    if (m == 0 || n == 0 || k == 0 || (k % 256) != 0)
        return GemmKernel::Ref;
    if (!find_shape(1, n, k))
        return GemmKernel::Ref;

    if (mode != Mode::Grouped) {
        if (m == 1)
            return GemmKernel::GemvTuned;
        if (m == 2)
            return GemmKernel::SmallM2Lds;
        if (m <= 4)
            return GemmKernel::SmallM4Lds;
        return GemmKernel::SmallM8Lds;
    }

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

template <Mode mode>
__global__ void gemv_dev(const uint32_t *codes, const Params *params, const uint32_t *a,
                         const int32_t *sums, const float *sx, int groups, float *out) {
    float value = gemv_row<mode>(codes, params, a, sums, *sx, groups);
    if (threadIdx.x % 32 == 0)
        out[blockIdx.x * 4 + threadIdx.x / 32] = value;
}

template <Mode mode>
inline void launch_projection(hipStream_t stream, const uint32_t *codes, const Params *params,
                              const uint32_t *a, unsigned stride_a_words, const int32_t *sums,
                              unsigned stride_sums, const float *sx, unsigned m, unsigned n,
                              unsigned k, float *out, unsigned stride_out) {
    unsigned groups = k / 256;
    GemmKernel sel = select_gemm_kernel(mode, m, n, k);
    switch (sel) {
    case GemmKernel::GemvTuned:
        if constexpr (mode == Grouped) {
            if (k == 4096) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<64, 16>), dim3(n / 2), dim3(128),
                                   0, stream, codes, params, a, sums, sx, out);
                return;
            }
            if (k == 6656) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<8, 26>), dim3(n / 16), dim3(128),
                                   0, stream, codes, params, a, sums, sx, out);
                return;
            }
            if (k == 19968) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_dev<16, 78>), dim3(n / 8), dim3(128),
                                   0, stream, codes, params, a, sums, sx, out);
                return;
            }
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_dev<mode>), dim3(n / 4), dim3(128), 0, stream,
                               codes, params, a, sums, sx, int(groups), out);
            return;
        }
        break;
    case GemmKernel::SmallM2Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<mode, 2, true>),
                           dim3((n + 3) / 4, (m + 1) / 2), dim3(128), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::SmallM4Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<mode, 4, true>),
                           dim3((n + 3) / 4, (m + 3) / 4), dim3(128), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::SmallM8Lds:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<mode, 8, true>),
                           dim3((n + 3) / 4, (m + 7) / 8), dim3(128), 0, stream, codes, params, a,
                           stride_a_words, sums, stride_sums, sx, m, n, groups, out, stride_out);
        return;
    case GemmKernel::Prefill8x16:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<8, 16, 1, 2>),
                               dim3((n + 15) / 16, (m + 7) / 8), dim3(64), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill8x64:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<8, 64, 2, 4>),
                               dim3((n + 63) / 64, (m + 7) / 8), dim3(64), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill16x16:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 16, 2, 2>),
                               dim3((n + 15) / 16, (m + 15) / 16), dim3(64), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill16x32:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 32, 2, 4>),
                               dim3((n + 31) / 32, (m + 15) / 16), dim3(64), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill16x64:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<16, 64, 4, 4>),
                               dim3((n + 63) / 64, (m + 15) / 16), dim3(64), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill32x64:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<32, 64, 4, 4>),
                               dim3((n + 63) / 64, (m + 31) / 32), dim3(128), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Prefill64x64:
        if constexpr (mode == Grouped) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_prefill<64, 64, 4, 4>),
                               dim3((n + 63) / 64, (m + 63) / 64), dim3(256), 0, stream, codes,
                               params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                               stride_out);
            return;
        }
        break;
    case GemmKernel::Ref:
        break;
    }
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_ref<mode>), dim3((n + 3) / 4, m), dim3(128), 0, stream,
                       codes, params, a, stride_a_words, sums, stride_sums, sx, m, n, groups, out,
                       stride_out);
}

#endif // __HIPCC__

} // namespace muse

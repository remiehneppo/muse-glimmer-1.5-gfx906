#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace muse::vision {
// Transpose group records once on upload. For W4, pair columns 0/4, 1/5,
// 2/6 and 3/7 so two masks recover two packed dot4 arguments.
template<int Bytes>
__global__ void group_major(const uint8_t *src, uint8_t *dst, int rows, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = (i % groups) * rows + i / groups;
    if constexpr (Bytes == 2)
        reinterpret_cast<uint16_t *>(dst)[j] = reinterpret_cast<const uint16_t *>(src)[i];
    else {
        constexpr int words = Bytes / 4;
        for (int k = 0; k < words; ++k) {
            unsigned v = reinterpret_cast<const unsigned *>(src)[i * words + k];
            if constexpr (Bytes == 16) {
                unsigned lo = (v & 15) | ((v & 240) << 4) | ((v & 3840) << 8) | ((v & 61440) << 12);
                unsigned h = v >> 16;
                unsigned hi = (h & 15) | ((h & 240) << 4) | ((h & 3840) << 8) | ((h & 61440) << 12);
                v = lo | (hi << 4);
            }
            reinterpret_cast<unsigned *>(dst)[j * words + k] = v;
        }
    }
}

// Eight lanes quantize one 32-element activation group. The integer sum
// supplies the affine correction for W4. W8 uses only the scale.
__global__ void quantize32(const float4 *x, unsigned *a, float2 *params, int rows, int groups) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int g = i / 8, lane = i % 8, j = (g % groups) * rows + g / groups;
    float4 v = x[i];
    v.x = isfinite(v.x) ? v.x : 0.0f;
    v.y = isfinite(v.y) ? v.y : 0.0f;
    v.z = isfinite(v.z) ? v.z : 0.0f;
    v.w = isfinite(v.w) ? v.w : 0.0f;
    float peak = fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)), fmaxf(fabsf(v.z),fabsf(v.w)));
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 8));
    float inv = isfinite(peak) && peak > 0.0f ? 127.f / peak : 0.f;
    int p = __float2int_rn(v.x * inv), q = __float2int_rn(v.y * inv);
    int r = __float2int_rn(v.z * inv), s = __float2int_rn(v.w * inv);
    a[8*j+lane] = (p & 255) | ((q & 255) << 8) | ((r & 255) << 16) | (unsigned(s) << 24);
    int sum = p + q + r + s;
    for (int d = 4; d; d /= 2) sum += __shfl_xor(sum, d, 8);
    if (!lane) params[j] = make_float2(peak / 127.f, float(sum));
}

// 4 Wave64 per 64x64 tile. Each thread owns a 4x4 register tile.
// Clamp inactive loads on a partial M tile. Never store those rows.
template<int Bits>
__global__ __launch_bounds__(256, 3) void gemm_a8(const unsigned *a, const float2 *ax, const unsigned *w,
                         const __half *meta, int rows, int cols, int groups, float *dst,
                         bool residual) {
    __shared__ unsigned aa[8][64], ww[8][64];
    __shared__ float2 ap[64], wp[64];
    int t = threadIdx.x, tm = (t / 16) * 4, tn = (t % 16) * 4;
    int m = blockIdx.y * 64, n = blockIdx.x * 64;
    int row = t / 4, part = t % 4;
    float acc[4][4] = {};
    for (int g = 0; g < groups; ++g) {
        int ai = g * rows + m, wi = g * cols + n;
        uint2 av = reinterpret_cast<const uint2 *>(a)[(ai + min(row,rows-m-1))*4 + part];
        uint2 bv;
        if constexpr (Bits == 4) {
            unsigned packed = w[wi * 4 + t];
            bv = make_uint2(packed & 0x0f0f0f0fu, (packed >> 4) & 0x0f0f0f0fu);
        } else {
            bv = reinterpret_cast<const uint2 *>(w)[wi * 4 + t];
        }
        if (t < 64) {
            ap[t] = ax[ai + min(t,rows-m-1)];
            if constexpr (Bits == 4)
                wp[t] = __half22float2(reinterpret_cast<const __half2 *>(meta)[wi+t]);
            else
                wp[t] = make_float2(float(meta[wi+t]),0.f);
        }
        int sw = row ^ (part << 3);
        aa[2*part][sw] = av.x;
        aa[2*part+1][sw] = av.y;
        ww[2*part][sw] = bv.x;
        ww[2*part+1][sw] = bv.y;
        __syncthreads();
        int dot[4][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int mask = (k/2) << 3;
            uint4 u = *reinterpret_cast<const uint4 *>(&aa[k][tm ^ mask]);
            uint4 v = *reinterpret_cast<const uint4 *>(&ww[k][tn ^ mask]);
            unsigned x[4] = {u.x,u.y,u.z,u.w}, y[4] = {v.x,v.y,v.z,v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot[i][j] = __builtin_amdgcn_sdot4(x[i],y[j],dot[i][j],false);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 pa = ap[tm+i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 pw = wp[tn+j];
                float value = float(dot[i][j]) * pw.x;
                if constexpr (Bits == 4) value = fmaf(float(dot[i][j]),pw.x,pa.y*pw.y);
                acc[i][j] = fmaf(pa.x,value,acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m+tm+i >= rows) continue;
        auto out = reinterpret_cast<float4 *>(dst + (m+tm+i)*cols + n+tn);
        float4 old = residual ? *out : make_float4(0,0,0,0);
        *out = make_float4(old.x+acc[i][0],old.y+acc[i][1],old.z+acc[i][2],old.w+acc[i][3]);
    }
}
} // namespace muse::vision

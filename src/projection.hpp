#pragma once
#include "device.hpp"
#include "quant.hpp"
#include <type_traits>

namespace muse {
template <int Width, class T> __device__ inline T reduce(T x) {
    for (int step = Width / 2; step; step /= 2)
        x += __shfl_xor(x, step, Width);
    return x;
}

// One independent 32-lane group for every activation or KV block.
template <class Block> __device__ inline void encode(float value, Block *out, int *error) {
    int lane = threadIdx.x % 32;
    if (!isfinite(value)) {
        atomicExch(error, 1);
        value = 0;
    }
    float peak = fabsf(value);
    for (int s = 16; s; s /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, s, 32));
    float raw = peak / 127.0f;
    auto dx = _Float16(raw);
    if (peak > 0 && (!(float(dx) > 0) || !isfinite(float(dx)))) {
        if (!lane)
            atomicExch(error, 1);
        raw = 0;
        dx = _Float16(0);
    }
    int a = raw > 0 ? int(roundf(value / raw)) : 0;
    a = max(-127, min(127, a));
    out->codes[lane] = int8_t(a);
    if (!lane)
        out->dx = dx;
    if constexpr (std::is_same_v<Block, A8>) {
        int sum = reduce<32>(a);
        if (!lane)
            out->sum = int16_t(sum);
    }
}

__global__ void quantize(const float *x, A8 *y, int count, int *error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        encode(x[i], y + i / 32, error);
}

__device__ inline int word(const void *src) {
    int v;
    __builtin_memcpy(&v, src, 4);
    return v;
}
__device__ inline int nibbles(const uint8_t *codes, int g, int t) {
    return (unsigned(word(codes + 32 * (g / 2) + 4 * t)) >> (4 * (g % 2))) & 0x0f0f0f0f;
}
__device__ inline int dot4(int q, int x, int acc = 0) {
    return __builtin_amdgcn_sdot4(q, x, acc, false);
}

// Each 8-lane subgroup owns one correction. Only lane zero contributes it.
template <class Weights>
__global__ void gemv(Weights w, const A8 *x, float *y, int blocks, int start = 0) {
    int row = blockIdx.x, l = threadIdx.x, g = l / 8, t = l % 8;
    float acc = 0;
    for (int b = 0; b < blocks; ++b) {
        auto v = group(w, (start + row) * blocks + b, g);
        const A8 &a = x[8 * b + g];
        int d = reduce<8>(dot4(nibbles(v.codes, g, t), word(a.codes + 4 * t)));
        if (!t)
            acc += v.apply(a, d);
    }
    acc = reduce<64>(acc);
    if (!l)
        y[row] = acc;
}

// 64 tokens by 64 rows, BK=128. Four 32-element groups per tile.
// All lanes, including those past M, participate in both barriers.
template <bool Paired = false, class Weights>
__global__ __launch_bounds__(256) void gemm(Weights w, const A8 *x, float *y, int m, int n, int blocks,
                                            int start = 0) {
    __shared__ int weights[64][4][8];
    __shared__ A8 acts[64][4];
    __shared__ float2 coeff[64][4];
    int tid = threadIdx.x, r = tid / 4, g = tid % 4;
    int first = blockIdx.y * 64, base = blockIdx.x * 64;
    int mi = tid / 16, ni = tid % 16;
    float acc[4][4] = {};
    for (int half = 0; half < 2 * blocks; ++half) {
        int row = start + base + r;
        int j = (half % 2) * 4 + g;
        size_t idx = Paired ? paired_index(row, blocks, half / 2) : size_t(row) * blocks + half / 2;
        auto v = group(w, idx, j);
        coeff[r][g] = make_float2(v.alpha, v.beta);
        for (int i = 0; i < 8; ++i)
            weights[r][g][i] = nibbles(v.codes, j, i);
        if (first + r < m)
            acts[r][g] = x[(first + r) * blocks * 8 + half * 4 + g];
        else
            __builtin_memset(&acts[r][g], 0, sizeof(A8));
        __syncthreads();
        for (int j = 0; j < 4; ++j) {
            int d[4][4] = {};
            for (int i = 0; i < 8; ++i)
                for (int a = 0; a < 4; ++a) {
                    int code = word(acts[mi + 16 * a][j].codes + 4 * i);
                    for (int b = 0; b < 4; ++b)
                        d[a][b] = dot4(weights[ni + 16 * b][j][i], code, d[a][b]);
                }
            for (int a = 0; a < 4; ++a) {
                auto &act = acts[mi + 16 * a][j];
                float dx = float(act.dx), sum = dx * act.sum;
                for (int b = 0; b < 4; ++b) {
                    float2 c = coeff[ni + 16 * b][j];
                    acc[a][b] += c.x * dx * d[a][b] - c.y * sum;
                }
            }
        }
        __syncthreads();
    }
    for (int a = 0; a < 4; ++a)
        if (first + mi + 16 * a < m)
            for (int b = 0; b < 4; ++b)
                y[(first + mi + 16 * a) * n + base + ni + 16 * b] = acc[a][b];
}

// K06 experimental 148-byte layout. Output rows are interleaved by pair.
__global__ void paired_gemv(Packed p, const A8 *x, float *y, int blocks) {
    int row = threadIdx.x / 32, lane = threadIdx.x % 32;
    int g = 2 * (lane / 8), t = lane % 8;
    float acc = 0;
    for (int b = 0; b < blocks; ++b) {
        size_t idx = paired_index(blockIdx.x * 2 + row, blocks, b);
        for (int i = g; i < g + 2; ++i) {
            auto &a = x[8 * b + i];
            auto v = group(p, idx, i);
            int q = nibbles(v.codes, i, t);
            int d = reduce<8>(dot4(q, word(a.codes + 4 * t)));
            if (!t)
                acc += v.apply(a, d);
        }
    }
    acc = reduce<32>(acc);
    if (!lane)
        y[blockIdx.x * 2 + row] = acc;
}
} // namespace muse

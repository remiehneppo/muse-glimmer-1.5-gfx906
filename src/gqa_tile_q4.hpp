#pragma once
#include "w4_layout.hpp"
#include "wave_attention.hpp"

#ifdef __HIPCC__
namespace muse {

// Benchmark only. One lane holds eight dimensions of Q and each 16-lane
// subgroup walks one split. Store consecutive pairs in separate LDS planes.
template <int Heads, bool Int8 = false>
__global__ __launch_bounds__(Heads * 16) void gqa_tile_attention_q4(
    const float *q, const KvQ4Group *keys, const KvQ4Group *values,
    float *pm, float *pl, float *po, int pos, int splits) {
    static_assert(Heads == 8 || Heads == 16);
    constexpr int tile = 16, lanes = 16, width = 8, pairs = width / 2;
    constexpr float log2e = 1.44269504089f, ln2 = 0.69314718056f;
    using Key = std::conditional_t<Int8, uint32_t, WaveHalf2>;
    __shared__ Key k[Int8 ? 2 : pairs][tile * lanes];
    __shared__ WaveHalf2 v[pairs][tile * lanes];
    int lane = threadIdx.x % lanes;
    int head = blockIdx.x * Heads + threadIdx.x / lanes;
    int kv_head = blockIdx.x * Heads / (kNumQHeads / kNumKVHeads);
    int seg = blockIdx.z;
    auto span = key_span(pos, false, seg, splits);
    const float *qh = q + head * kHeadDim + lane * width;
    WaveHalf2 query[pairs];
    uint32_t packed[2] = {};
    float scale = 0;
    int sum_q = 0;
    if constexpr (Int8) {
        // One symmetric query scale per 32 components. Pack even and odd
        // dimensions separately to match the low/high nibbles of a KV word.
        float peak_q = 0;
#pragma unroll
        for (int i = 0; i < width; ++i)
            peak_q = fmaxf(peak_q, fabsf(qh[i]));
        peak_q = fmaxf(peak_q, __shfl_xor(peak_q, 2, 4));
        peak_q = fmaxf(peak_q, __shfl_xor(peak_q, 1, 4));
        scale = peak_q * (kInvSqrtHeadDim * log2e / 127.0f);
        float inv = peak_q > 0 ? 127.0f / peak_q : 0;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            int a = __float2int_rn(qh[i] * inv);
            sum_q += a;
            packed[i % 2] |= (uint32_t(a) & 255u) << (8 * (i / 2));
        }
    } else {
#pragma unroll
        for (int i = 0; i < width; ++i)
            query[i / 2][i % 2] = _Float16(qh[i] * (kInvSqrtHeadDim * log2e));
    }
    float peak = -INFINITY, sum = 0, acc[width] = {};
    for (int off = 0; off < span.length; off += tile) {
        int count = min(tile, span.length - off);
        for (int j = threadIdx.x; j < count * lanes; j += Heads * lanes) {
            int row = (span.first + off + j / lanes) * kNumKVHeads + kv_head;
            int group = row * kKvQ4GroupsPerHead + lane / 4;
            int d = (lane % 4) * width;
            if constexpr (Int8) {
                k[0][j] = keys[group].codes[lane % 4];
                k[1][j] = uint32_t(keys[group].scale_bits) | (uint32_t(keys[group].offset_bits) << 16);
            }
#pragma unroll
            for (int i = 0; i < pairs; ++i) {
                auto decode = [&](const KvQ4Group *cache) {
                    return WaveHalf2{_Float16(kv_q4_dequant_elem(cache[group], d + 2 * i)),
                                     _Float16(kv_q4_dequant_elem(cache[group], d + 2 * i + 1))};
                };
                if constexpr (!Int8)
                    k[i][j] = decode(keys);
                v[i][j] = decode(values);
            }
        }
        __syncthreads();
#pragma clang loop unroll_count(4)
        for (int t = 0; t < count; ++t) {
            int j = t * lanes + lane;
            float x = 0;
            if constexpr (Int8) {
                __half2 meta;
                __builtin_memcpy(&meta, &k[1][j], sizeof(meta));
                float2 so = __half22float2(meta);
                int dot = lane_dot(k[0][j], packed[0], packed[1]);
                x = fmaf(so.y, float(sum_q), float(dot)) * (scale * so.x);
            } else {
#pragma unroll
                for (int i = 0; i < pairs; ++i)
                    x = __builtin_amdgcn_fdot2(query[i], k[i][j], x, false);
            }
            float score = sum_half_score(x);
            float p = (peak == -INFINITY || score == -INFINITY) ? 0.0f : exp2f(-fabsf(score - peak));
            if (score > peak) {
                peak = score;
                sum *= p;
#pragma unroll
                for (int i = 0; i < width; ++i)
                    acc[i] *= p;
                p = 1;
            }
            sum += p;
#pragma unroll
            for (int i = 0; i < width; ++i)
                acc[i] = fmaf(p, float(v[i / 2][j][i % 2]), acc[i]);
        }
        __syncthreads();
    }
    int idx = head * splits + seg;
    if (!lane) {
        pm[idx] = peak * ln2;
        pl[idx] = sum;
    }
    __builtin_memcpy(po + idx * kHeadDim + lane * width, acc, sizeof(acc));
}
} // namespace muse
#endif

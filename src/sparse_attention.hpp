#pragma once
// P15-06: opt-in block-sparse Global prefill attention (approximate).
//
// Per Global layer and chunk, per KV head and per group of 1, 2 or 4 query rows (one FA2 block row):
//   1. summarize every 64-key block by per-dimension min/max of the dequantized Q4 keys,
//   2. score each block with the Quest-style bound  max_head (q+ . max + q- . min) / |q|  using the
//      16 query heads of the FIRST row of the group,
//   3. keep block 0, the blocks of the chunk itself and a recent window, plus the top-k scored
//      older blocks, as an ascending list,
//   4. run FA2 over those blocks only (`prefill_attention_fa2_s<..., Sparse = true>`).
// A group's list depends only on its first row's query and on keys before the chunk, so a row
// never sees information from later tokens (prefix KV reuse stays valid). The lists still depend
// on the chunk boundaries. Decode and verify stay dense.
#include "device.hpp"
#include "prefill_attention.hpp"
#include <algorithm>
#include <vector>
#include <stdexcept>

#ifdef __HIPCC__
namespace muse {

// Block `b` of KV head `kvh`: min and max of every dimension. Layout [kvh][dim][block].
__global__ __launch_bounds__(kHeadDim) void sparse_block_summary(const KvQ4Group *__restrict__ keys,
                                                                 float *__restrict__ mn,
                                                                 float *__restrict__ mx,
                                                                 int kv_end, int first) {
    const int b = first + blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int g = d >> 5, w = (d >> 3) & 3, shift = (d & 7) * 4;
    const int end = min(b * kSparseKeys + kSparseKeys, kv_end);
    float lo = INFINITY, hi = -INFINITY;
    for (int key = b * kSparseKeys; key < end; ++key) {
        const KvQ4Group &grp = keys[(size_t(key) * kNumKVHeads + kvh) * kKvQ4GroupsPerHead + g];
        float2 sb = q4_scale_bias(grp);
        float v = fmaf(float((grp.codes[w] >> shift) & 15u), sb.x, sb.y);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    size_t o = (size_t(kvh) * kHeadDim + d) * kSparseMaxBlocks + b;
    mn[o] = lo;
    mx[o] = hi;
}

// Query of head `hh` of KV head `kvh` for the first row of group `g`, split into positive and
// negative parts and normalized: qmat[kvh][g][hh] = [max(q, 0), min(q, 0)] / |q|.
__global__ __launch_bounds__(kHeadDim) void sparse_q_prep(const float *__restrict__ q,
                                                          float *__restrict__ qmat, int rows) {
    const int hh = blockIdx.x, g = blockIdx.y, kvh = blockIdx.z, d = threadIdx.x;
    const float v = q[(size_t(g * rows) * kNumQHeads + kvh * kHeadsPerKV + hh) *
                          kHeadDim + d];
    float s = v * v;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1)
        s += __shfl_xor(s, k);
    __shared__ float part[2];
    if ((d & 63) == 0)
        part[d >> 6] = s;
    __syncthreads();
    const float inv = rsqrtf(part[0] + part[1] + 1e-12f);
    float *dst = qmat + ((size_t(kvh) * kSparseMaxGroups + g) * kHeadsPerKV + hh) * 2 * kHeadDim;
    dst[d] = fmaxf(v, 0.0f) * inv;
    dst[kHeadDim + d] = fminf(v, 0.0f) * inv;
}

// score[kvh][g][b] = max over the 16 heads of qmat . [max_b; min_b]. One thread per block.
__global__ __launch_bounds__(256) void sparse_block_score(const float *__restrict__ qmat,
                                                          const float *__restrict__ mn,
                                                          const float *__restrict__ mx,
                                                          float *__restrict__ score, int nblocks) {
    const int g = blockIdx.y, kvh = blockIdx.z;
    __shared__ float qs[kHeadsPerKV * 2 * kHeadDim];
    const float *src = qmat + (size_t(kvh) * kSparseMaxGroups + g) * kHeadsPerKV * 2 * kHeadDim;
    for (int i = threadIdx.x; i < kHeadsPerKV * 2 * kHeadDim; i += 256)
        qs[i] = src[i];
    __syncthreads();
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b >= nblocks)
        return;
    float acc[kHeadsPerKV] = {};
    for (int d = 0; d < kHeadDim; ++d) {
        const size_t o = (size_t(kvh) * kHeadDim + d) * kSparseMaxBlocks + b;
        const float hi = mx[o], lo = mn[o];
#pragma unroll
        for (int h = 0; h < kHeadsPerKV; ++h)
            acc[h] = fmaf(qs[h * 2 * kHeadDim + d], hi, fmaf(qs[h * 2 * kHeadDim + kHeadDim + d], lo, acc[h]));
    }
    float best = acc[0];
#pragma unroll
    for (int h = 1; h < kHeadsPerKV; ++h)
        best = fmaxf(best, acc[h]);
    score[(size_t(kvh) * kSparseMaxGroups + g) * kSparseMaxBlocks + b] = best;
}

// One Wave64 per list. Search the ordered FP32 bit patterns for the kth
// largest score. Each lane owns a consecutive range, so a wave scan breaks
// ties in block order and emits the sorted list without a second sort.
template <int Items>
__global__ __launch_bounds__(64) void sparse_select_wave(const float *__restrict__ score,
                                                         int32_t *__restrict__ list,
                                                         int pos, int m, int topk) {
    const int lane = threadIdx.x;
    const int group = blockIdx.y * kSparseMaxGroups + blockIdx.x;
    const int end = max(1, pos / kSparseKeys - kSparseRecent);
    const int blocks = (pos + m + kSparseKeys - 1) / kSparseKeys;
    const int first = lane * Items;
    const int want = min(topk, end - 1);
    unsigned keys[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int b = first + i;
        float v = b > 0 && b < end ? score[group * kSparseMaxBlocks + b] : -INFINITY;
        unsigned bits = v == 0.0f ? 0u : __float_as_uint(v);
        // Negative values reverse order. Reserve zero for non-candidates.
        keys[i] = v > -INFINITY
                      ? bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u)
                      : 0u;
    }
    auto sum = [](int n) {
#pragma unroll
        for (int d = 32; d; d >>= 1)
            n += __shfl_xor(n, d);
        return n;
    };
    auto before = [=](int n) {
        int inclusive = n;
#pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int prev = __shfl_up(inclusive, d);
            if (lane >= d)
                inclusive += prev;
        }
        return inclusive - n;
    };
    unsigned threshold = 0;
#pragma clang loop unroll(disable)
    for (unsigned bit = 0x80000000u; bit; bit >>= 1) {
        const unsigned test = threshold | bit;
        int count = 0;
#pragma unroll
        for (int i = 0; i < Items; ++i)
            count += keys[i] >= test;
        if (sum(count) >= want)
            threshold = test;
    }
    static_assert(Items <= 64);
    unsigned long long keep = 0, tied = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        if (keys[i] > threshold)
            keep |= 1ull << i;
        if (keys[i] == threshold && threshold)
            tied |= 1ull << i;
    }
    int take = want - sum(__popcll(keep)) - before(__popcll(tied));
    while (tied && take-- > 0) {
        keep |= tied & -tied;
        tied &= tied - 1;
    }
    int offset = 2 + before(__popcll(keep));
    int32_t *dst = list + group * kSparseListStride;
    while (keep) {
        dst[offset++] = first + __ffsll(keep) - 1;
        keep &= keep - 1;
    }
    int selected = __shfl(offset, 63) - 2;
    if (lane == 0) {
        dst[0] = 1 + selected + blocks - end;
        dst[1] = 0;
    }
    if (end + lane < blocks)
        dst[2 + selected + lane] = end + lane;
}

inline void launch_sparse_select(hipStream_t stream, int groups, const float *score, int32_t *list,
                                 int pos, int m, int topk) {
    auto launch = [&]<int Items>() {
        hipLaunchKernelGGL(sparse_select_wave<Items>, dim3(groups, kNumKVHeads), 64, 0, stream,
                           score, list, pos, m, topk);
    };
    const int blocks = pos / kSparseKeys;
    if (blocks <= 1024)
        launch.template operator()<16>();
    else if (blocks <= 2048)
        launch.template operator()<32>();
    else
        launch.template operator()<64>();
}

struct SparseScratch {
    Buffer mn, mx, qmat, score, list;
    static constexpr size_t plane = size_t(kNumKVHeads) * kHeadDim * kSparseMaxBlocks;
    static constexpr size_t estimated_bytes(int global_layers) {
        const size_t summary = plane * size_t(global_layers) * sizeof(float);
        const size_t qmat_bytes =
            size_t(kNumKVHeads) * kSparseMaxGroups * kHeadsPerKV * 2u * kHeadDim * sizeof(float);
        const size_t score_bytes =
            size_t(kNumKVHeads) * kSparseMaxGroups * kSparseMaxBlocks * sizeof(float);
        const size_t list_bytes =
            size_t(kNumKVHeads) * kSparseMaxGroups * kSparseListStride * sizeof(int32_t);
        return 2u * summary + qmat_bytes + score_bytes + list_bytes;
    }
    // Only complete 64-key blocks can survive a chunk boundary. Never share
    // summaries across Global layers or restore them from a different session.
    std::vector<int> valid;
    const SparseConfig config;
    const int topk, rows;
    const bool adaptive;
    const unsigned dense_mask;
    int budget(int pos) const { return config.budget(pos); }
    bool enabled(int pos, int m, int layer) const { return config.enabled(pos, m, layer); }
    SparseScratch(int topk_, int capacity, int chunk, int rows_ = kSparseRowsPerGroup,
                  int layers = 1, bool adaptive_ = false, unsigned dense_mask_ = 0)
        : valid(layers), config{adaptive_ ? 256 : topk_, rows_, adaptive_, dense_mask_},
          topk(config.topk), rows(config.rows), adaptive(config.adaptive),
          dense_mask(config.dense_mask) {
        config.validate(capacity, chunk, layers);
        const size_t summary = plane * layers * sizeof(float);
        mn.allocate(summary);
        mx.allocate(summary);
        qmat.allocate(size_t(kNumKVHeads) * kSparseMaxGroups * kHeadsPerKV * 2 * kHeadDim * sizeof(float));
        score.allocate(size_t(kNumKVHeads) * kSparseMaxGroups * kSparseMaxBlocks * sizeof(float));
        list.allocate(size_t(kNumKVHeads) * kSparseMaxGroups * kSparseListStride * sizeof(int32_t));
    }
    // Blocks per split for FA2: an upper bound of the list length divided across the splits.
    int blocks_per_split(int pos, int m) const { return config.blocks_per_split(pos, m); }
    void truncate(int pos) {
        for (int &n : valid)
            n = std::min(n, pos / kSparseKeys);
    }

    void select(hipStream_t stream, const KvQ4Group *keys, const float *q, int pos, int m,
                int layer = 0) {
        const int kv_end = pos + m, nb = (kv_end + kSparseKeys - 1) / kSparseKeys;
        const int groups = (m + rows - 1) / rows;
        const int first = std::min(valid.at(layer), pos / kSparseKeys);
        auto *lo = mn.as<float>() + layer * plane;
        auto *hi = mx.as<float>() + layer * plane;
        hipLaunchKernelGGL(sparse_block_summary, dim3(nb - first, kNumKVHeads), dim3(kHeadDim),
                           0, stream, keys, lo, hi, kv_end, first);
        valid[layer] = kv_end / kSparseKeys;
        hipLaunchKernelGGL(sparse_q_prep, dim3(kHeadsPerKV, groups, kNumKVHeads), dim3(kHeadDim), 0,
                           stream, q, qmat.as<float>(), rows);
        hipLaunchKernelGGL(sparse_block_score, dim3((nb + 255) / 256, groups, kNumKVHeads), dim3(256),
                           0, stream, qmat.as<float>(), lo, hi, score.as<float>(), nb);
        launch_sparse_select(stream, groups, score.as<float>(), list.as<int32_t>(), pos, m, budget(pos));
    }

    void attend(hipStream_t stream, const KvQ4Group *k, const KvQ4Group *v, const float *q,
                const float *gate, float *out, float *pm, float *pl, float *po,
                int pos, int slots, int m, bool int8) const {
        launch_sparse_fa2(stream, q, k, v, gate, out, pm, pl, po, pos, slots, m,
                          list.as<int32_t>(), blocks_per_split(pos, m), rows, int8);
    }
};

} // namespace muse
#endif

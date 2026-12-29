#pragma once

#include "sparse_attention.hpp"
#include <cmath>
#include <cstdio>

namespace muse {

// Diagnostic only. Reuse dead partials after dense reduction, leaving the dense
// output and KV untouched so errors never propagate into the next layer.
template <typename Copy>
void audit_sparse_layer(hipStream_t stream, int layer, int pos, int m, int slots,
                        const KvQ4Group *keys, const KvQ4Group *values, const float *q,
                        const float *gate, const float *dense, float *pm, float *pl,
                        float *po, Copy copy) {
    const size_t n = size_t(m) * kNumQHeads * kHeadDim;
    auto ref = copy(dense, n);
    double norm = 0;
    for (double x : ref)
        norm += x * x;
    Buffer alternate;
    alternate.allocate(n * sizeof(float));
    auto *out = alternate.as<float>();
    for (int rows : {1, 2, 4}) {
        for (int k : {128, 192, 256}) {
            SparseScratch sp(k, pos + m, m, rows);
            sp.select(stream, keys, q, pos, m);
            sp.attend(stream, keys, values, q, gate, out, pm, pl, po, pos, slots, m, false);
            hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0,
                               stream, pm, pl, po, gate, out, m, kSparseSplits);
            auto candidate = copy(out, n);
            double err = 0;
            for (size_t i = 0; i < n; ++i) {
                const double delta = double(candidate[i]) - ref[i];
                err += delta * delta;
            }
            // Mean top-k softmax mass of selector bounds, excluding forced
            // blocks. This is a proxy, not the actual attention probability.
            double mass = 0;
            const int groups = (m + rows - 1) / rows;
            for (int h = 0; h < kNumKVHeads; ++h) {
                auto scores = copy(sp.score.as<float>() + h * kSparseMaxGroups * kSparseMaxBlocks,
                                   size_t(groups) * kSparseMaxBlocks);
                for (int g = 0; g < groups; ++g) {
                    const int n_blocks = pos / kSparseKeys - kSparseRecent;
                    if (n_blocks <= 1)
                        continue;
                    auto base = scores.begin() + g * kSparseMaxBlocks;
                    auto end = base + n_blocks;
                    std::sort(base + 1, end, std::greater<float>());
                    double total = 0, kept = 0;
                    for (auto it = base + 1; it != end; ++it) {
                        double weight = std::exp(double(*it) - base[1]);
                        total += weight;
                        if (it - base <= k)
                            kept += weight;
                    }
                    if (total > 0)
                        mass += kept / total;
                }
            }
            if (!(norm > 0) || !std::isfinite(norm + err + mass))
                throw std::runtime_error("invalid sparse audit values");
            std::fprintf(stderr, "sparse_audit %d %d %d %d %.9g %.9g\n", pos, layer, rows, k,
                         std::sqrt(err / norm), mass / (groups * kNumKVHeads));
        }
    }
}

} // namespace muse

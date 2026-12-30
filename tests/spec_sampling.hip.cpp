#include "sampling_kernels.hpp"
// Standalone, model-free MI50 check. Optionally pass grouped FP32 logits.bin.
#include "device.hpp"
#include "dflash_kernels.hpp"
#include "hip_graph_slot.hpp"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>

using namespace muse;

template <class T> struct Array : Buffer {
    explicit Array(size_t n) { allocate(n * sizeof(T)); }
    T *get() { return as<T>(); }
    void put(const T *p, size_t n) { HIP(hipMemcpy(ptr, p, n * sizeof(T), hipMemcpyHostToDevice)); }
    void read(T *p, size_t n) { HIP(hipMemcpy(p, ptr, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

int oracle(const SpecSamples &s, int row, int draft, int target) {
    auto &p = s.p[row];
    auto &q = s.q[row];
    auto prob = [](const auto &dist, int id) {
        double sum = 0;
        for (size_t j = 0; j < std::size(dist.ids); ++j)
            if (dist.ids[j] == id)
                sum += dist.mass[j];
        return sum;
    };
    double qx = prob(q, draft);
    if (qx > 0 && s.acceptance[row] < std::min(1., prob(p, draft) / qx))
        return draft;
    double cdf[64]{};
    for (int j = 0; j < 64; ++j)
        cdf[j] = (j ? cdf[j - 1] : 0.) + std::max(p.mass[j] - prob(q, p.ids[j]), 0.);
    if (!cdf[63])
        return target;
    return p.ids[std::upper_bound(cdf, cdf + 64, s.target[row] * cdf[63]) - cdf];
}

void check_target(const float *row, int k, float temp, float top_p, const Distribution<64> &p) {
    std::vector<int> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    auto logit = [&](int i) { return std::isfinite(row[i]) ? row[i] : -FLT_MAX; };
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) { return logit(a) == logit(b) ? a < b : logit(a) > logit(b); });
    double weights[64]{}, sum = 0;
    for (int j = 0; j < k; ++j)
        sum += weights[j] = std::exp((double(logit(order[j])) - logit(order[0])) / temp);
    int keep = 0;
    double kept = 0;
    while (keep < k && kept < top_p * sum)
        kept += weights[keep++];
    for (int j = 0; j < 64; ++j) {
        assert(p.ids[j] == (j < keep ? order[j] : -1));
        assert(std::abs(p.mass[j] - (j < keep ? weights[j] / kept : 0.)) < 2e-6);
    }
}

// The most likely ID alone reaches 0.5, even for a tie (lowest ID wins).
void check_full_vocab() {
    Array<float> x(vocab), scratch(vocab + kFullVocabBlocks);
    Array<int> ids(kFullVocabBlocks), out(32);
    Array<uint64_t> rng(1);
    uint64_t seed = 906;
    rng.put(&seed, 1);
    auto *m = scratch.get();
    for (float second : {-.1f, 0.f}) {
        std::vector<float> row(vocab, -1000.f);
        row[255] = 0;
        row[512] = second;
        x.put(row.data(), vocab);
        full_vocab_max_stage1<<<kFullVocabBlocks, 256>>>(x.get(), vocab, m, ids.get());
        full_vocab_weights<<<kFullVocabBlocks, 256>>>(x.get(), vocab, 1.f, m, m + kFullVocabBlocks);
        for (int j = 0; j < 32; ++j)
            full_vocab_pick_stage2<<<1, 256>>>(x.get(), vocab, .5f,
                                               m + kFullVocabBlocks, rng.get(), out.get() + j);
        int result[32];
        out.read(result, 32);
        for (int id : result)
            assert(id == 255);
    }
}

int main(int argc, char **argv) {
    require_mi50();
    check_full_vocab();
    constexpr int rows = 16;
    Array<float> x(rows * vocab), vals(rows * 4096), unary(rows * 16);
    Array<int> ids(rows * 4096), out(rows + 1), solo(rows), candidates(rows * 16), draft(rows);
    Array<uint16_t> h(rows * 256), pred(16 * 256), succ(16 * 256);
    Array<uint64_t> rng(1);
    Array<SpecSamples> buf(1);
    std::vector<float> logits(rows * vocab);
    std::vector<int> cid(rows * 16);
    std::vector<float> score(rows * 16);
    std::vector<uint16_t> ones(rows * 256, host_f32_to_bf16_rtne(1));
    h.put(ones.data(), ones.size());
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < rows; ++i) {
            cid[i * 16 + j] = j;
            score[i * 16 + j] = -j * .25f;
        }
        ones[j * 256] = host_f32_to_bf16_rtne(j * .125f);
        std::fill_n(ones.data() + j * 256 + 1, 255, 0);
    }
    pred.put(ones.data(), ones.size());
    succ.put(ones.data(), ones.size());
    candidates.put(cid.data(), cid.size());
    unary.put(score.data(), score.size());
    int tested = 0, decisions = 0, accepted = 0;
    std::mt19937_64 seeds(906);
    for (int test = 0; test < (argc > 1 ? 5 : 4); ++test) {
        int k = test == 1 ? 2 : test == 2 ? 17 : 64;
        float temp = test == 2 ? .17f : 1.f, top_p = test == 1 ? .500001f : .95f;
        for (int i = 0; i < rows; ++i) {
            float *row = logits.data() + i * vocab;
            std::fill_n(row, vocab, -1000.f);
            for (int j = 0; j < 80; ++j)
                row[j + (test == 3 ? vocab - 80 : 0)] = test == 1 ? 0 : -j * .125f;
            row[128] = NAN;
            row[129] = INFINITY;
            if (test == 2)
                row[0] = 12.f;
        }
        if (test == 4) {
            std::ifstream file(argv[1], std::ios::binary);
            if (!file.read(reinterpret_cast<char *>(logits.data()), logits.size() * sizeof(float)))
                throw std::runtime_error("missing 16 FP32 rows");
        }
        x.put(logits.data(), logits.size());
        // Compare every candidate and score, including ties and nonfinite inputs.
        size_t count = size_t(rows) * 64 * k;
        std::vector<float> ref_vals(count), fused_vals(count);
        std::vector<int> ref_ids(count), fused_ids(count);
        topk_stage1<64, true><<<dim3(64, rows), 256>>>(x.get(), vocab, k, vals.get(), ids.get());
        vals.read(fused_vals.data(), count);
        ids.read(fused_ids.data(), count);
        apply_softcap<<<(logits.size() + 255) / 256, 256>>>(x.get(), logits.size());
        topk_stage1<64><<<dim3(64, rows), 256>>>(x.get(), vocab, k, vals.get(), ids.get());
        vals.read(ref_vals.data(), count);
        ids.read(ref_ids.data(), count);
        assert(ref_vals == fused_vals && ref_ids == fused_ids);
        x.put(logits.data(), logits.size());
        topk_stage1<64><<<dim3(64, rows), 256>>>(x.get(), vocab, k, vals.get(), ids.get());
        for (int trial = 0; trial < 32; ++trial) {
            uint64_t seed = seeds();
            rng.put(&seed, 1);
            prepare_spec_samples<<<1, 64>>>(buf.get(), rng.get(), temp);
            dflash_selector_walk_kernel<16><<<1, 256>>>(candidates.get(), unary.get(), rows - 1, 3,
                                                        h.get(), pred.get(), succ.get(), 256,
                                                        draft.get(), nullptr, buf.get());
            topk_topp_sample_stage2<<<dim3(1, rows), 256>>>(vals.get(), ids.get(), 64 * k, k, temp,
                                                            top_p, nullptr, out.get(), buf.get());
            int before[rows], after[rows + 1], drafts[rows], expected[rows];
            out.read(before, rows);
            reject_drafts<<<rows - 1, 64>>>(buf.get(), draft.get(), out.get());
            matching_prefix<<<1, 64>>>(buf.get(), draft.get(), out.get(), rows, true);
            out.read(after, rows + 1);
            draft.read(drafts, rows - 1);
            SpecSamples samples{};
            buf.read(&samples, 1);
            if (!trial)
                for (int i = 0; i < rows; ++i)
                    check_target(logits.data() + i * vocab, k, temp, top_p, samples.p[i]);
            for (int i = 0; i < rows; ++i) {
                topk_topp_sample_stage2<<<1, 256>>>(vals.get() + 64 * k * i, ids.get() + 64 * k * i,
                                                    64 * k, k, temp, top_p, rng.get(), solo.get() + i);
                uint64_t state;
                rng.read(&state, 1);
                assert(state == samples.after[i]);
            }
            solo.read(expected, rows);
            assert(before[rows - 1] == after[rows - 1]);
            int match = 0;
            while (match < rows - 1 && after[match] == drafts[match])
                ++match;
            assert(after[rows] == match);
            for (int i = 0; i < rows; ++i) {
                assert(before[i] == expected[i]);
                ++tested;
                if (test == 1)
                    assert(before[i] == 0 || before[i] == 1);
                if (i == rows - 1)
                    break;
                int prev = i ? drafts[i - 1] : 3;
                double sum = 0, cdf = 0;
                double weights[16];
                for (int j = 0; j < 16; ++j)
                    sum += weights[j] = std::exp((-j * .25 + prev * j / 64.) / temp);
                int chosen = 0;
                for (int j = 0; j < 16; ++j) {
                    assert(std::abs(samples.q[i].mass[j] - weights[j] / sum) < 1e-6);
                    cdf += weights[j] / sum;
                    chosen += cdf <= samples.proposal[i];
                }
                assert(chosen == drafts[i]);
                assert(oracle(samples, i, drafts[i], before[i]) == after[i]);
                accepted += drafts[i] == after[i];
                ++decisions;
            }
        }
    }
    // Measure only Top-K + nucleus sampling. Both alternatives sample the
    // same 16 rows with the same initial cursor. Exclude host copies.
    hipStream_t stream;
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t start, end;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&end));
    HipGraphSlot graphs[2];
    for (int batched : {0, 1}) {
        bool captured = graphs[batched].capture(stream, [&] {
            int batch = batched ? rows : 1;
            if (batched)
                prepare_spec_samples<<<1, 64, 0, stream>>>(buf.get(), rng.get(), 1.f);
            for (int i = 0; i < rows; i += batch) {
                topk_stage1<64><<<dim3(64, batch), 256, 0, stream>>>(x.get() + i * vocab, vocab, 64,
                                                                     vals.get(), ids.get());
                topk_topp_sample_stage2<<<dim3(1, batch), 256, 0, stream>>>(
                    vals.get(), ids.get(), 4096, 64, 1.f, .95f, rng.get(), out.get() + i,
                    batched ? buf.get() : nullptr);
            }
        });
        assert(captured && graphs[batched].launch(stream));
        HIP(hipStreamSynchronize(stream));
    }
    std::vector<float> times[2];
    for (int round = 0; round < 5; ++round) {
        uint64_t seed = seeds();
        int reference[rows];
        for (int b : {0, 1, 1, 0}) {
            rng.put(&seed, 1);
            HIP(hipEventRecord(start, stream));
            assert(graphs[b].launch(stream));
            HIP(hipEventRecord(end, stream));
            HIP(hipEventSynchronize(end));
            float ms = 0;
            HIP(hipEventElapsedTime(&ms, start, end));
            times[b].push_back(ms);
            int actual[rows];
            out.read(actual, rows);
            if (b)
                assert(std::equal(actual, actual + rows, reference));
            else
                std::copy_n(actual, rows, reference);
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(end));
    HIP(hipStreamDestroy(stream));
    for (auto &t : times)
        std::sort(t.begin(), t.end());
    std::cout << "{\"gfx\":\"gfx906\",\"seeds_per_case\":32,\"trace_rows\":" << (argc > 1 ? rows : 0)
              << ",\"target_parity_rows\":" << tested << ",\"fp64_decisions\":" << decisions
              << ",\"serial_16_rows_median_ms\":" << (times[0][4] + times[0][5]) / 2
              << ",\"batch_16_rows_median_ms\":" << (times[1][4] + times[1][5]) / 2
              << ",\"accepted\":" << accepted << ",\"mismatches\":0}\n";
}

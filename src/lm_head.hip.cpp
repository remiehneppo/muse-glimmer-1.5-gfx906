#include "bench_stats.hpp"
#include "dispatch_gemm.hpp"
#include "gemv.hpp"
#include "hip_bench.hpp"
#include "lm_head_kernels.hpp"
#include "sampling_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace muse;

// Benchmark only. No change to the runtime projection schedule.
struct SamplingStore {
    template <unsigned, unsigned, unsigned RegM, unsigned RegN>
    __device__ __forceinline__ void operator()(uint32_t *, const float (&acc)[RegM][RegN],
                                               const float *sx, unsigned m, unsigned n,
                                               unsigned base, unsigned tm, unsigned tn,
                                               unsigned, unsigned stride, float *out) const {
#pragma unroll
        for (unsigned i = 0; i < RegM; ++i) {
            unsigned row = tm * RegM + i;
#pragma unroll
            for (unsigned j = 0; j < RegN; ++j) {
                unsigned col = base + tn * RegN + j;
                if (row < m && col < n)
                    out[size_t(row) * stride + col] = softcap_logit(acc[i][j] * sx[row]);
            }
        }
    }
};

constexpr unsigned kWarmup = 6;
constexpr unsigned kRepeats = 40;

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template <class Launcher> double measure_us(Launcher &&launch, hipStream_t stream, double &p95) {
    for (unsigned i = 0; i < kWarmup; ++i)
        launch();
    HIP(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(kRepeats);
    Event s, e;
    for (unsigned i = 0; i < kRepeats; ++i) {
        HIP(hipEventRecord(s.handle, stream));
        launch();
        HIP(hipEventRecord(e.handle, stream));
        HIP(hipEventSynchronize(e.handle));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, s.handle, e.handle));
        samples.push_back(double(ms) * 1000.0);
    }
    auto t = timing(samples);
    p95 = t.p95;
    return t.p50;
}

// Check tie-breaking across tiles, all-negative logits, and saturated softcap.
void test_greedy_edge_cases(hipStream_t stream) {
    const int num_blocks = 1024;
    auto run_stage2 = [&](const std::vector<float> &vals, const std::vector<int32_t> &ids,
                          int32_t expected_id) {
        Buffer d_v, d_i, d_out_id, d_out_val;
        upload(d_v, vals, stream);
        upload(d_i, ids, stream);
        d_out_id.allocate(sizeof(int32_t));
        d_out_val.allocate(sizeof(float));
        hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream, d_v.as<float>(),
                           d_i.as<int32_t>(), num_blocks, d_out_id.as<int32_t>(),
                           d_out_val.as<float>());
        int32_t got_id = -1;
        HIP(hipMemcpyAsync(&got_id, d_out_id.ptr, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        if (got_id != expected_id)
            throw std::runtime_error("greedy tie-break failed: expected " +
                                     std::to_string(expected_id) + " got " +
                                     std::to_string(got_id));
    };

    // Case 1: Tie across tiles (index 700 has smaller ID 42, index 10 has larger ID 999, same value)
    std::vector<float> vals(num_blocks, -5.0f);
    std::vector<int32_t> ids(num_blocks);
    for (int i = 0; i < num_blocks; ++i)
        ids[i] = i * 4;
    vals[10] = 3.5f;
    ids[10] = 999;
    vals[700] = 3.5f;
    ids[700] = 42;
    run_stage2(vals, ids, 42);

    // Case 2: All negative logits
    std::fill(vals.begin(), vals.end(), -19.5f);
    for (int i = 0; i < num_blocks; ++i)
        ids[i] = i * 4;
    vals[513] = -12.25f;
    ids[513] = 513 * 4;
    run_stage2(vals, ids, 513 * 4);

    // Case 3: Saturated softcap (+20.0f) across multiple tiles -> smallest ID wins
    std::fill(vals.begin(), vals.end(), 19.0f);
    vals[900] = 20.0f;
    ids[900] = 100000;
    vals[300] = 20.0f;
    ids[300] = 1234;
    run_stage2(vals, ids, 1234);
}
} // namespace

int main() {
    try {
        require_mi50();
        Stream stream;
        test_greedy_edge_cases(stream.handle);

        const int n = vocab, k = 6656, groups = k / 256;
        uint32_t rng = 906u;
        std::vector<uint32_t> codes(size_t(n) * (k / 8));
        for (auto &w : codes)
            w = next_u32(rng);
        std::vector<Params> params(size_t(n) * groups);
        for (size_t i = 0; i < params.size(); ++i)
            params[i] = Params{_Float16((i % 2 == 0) ? 0.01583f : 0.03167f), _Float16(-7.5f)};
        std::vector<int8_t> a(k);
        for (int i = 0; i < k; ++i)
            a[i] = int8_t(int(next_u32(rng) % 255u) - 127);
        std::vector<int32_t> sums(groups, 0);
        for (int g = 0; g < groups; ++g)
            for (int i = 0; i < 256; ++i)
                sums[g] += a[g * 256 + i];
        float sx = 0.05f;

        Buffer d_codes, d_params, d_a, d_sums, d_logits, d_bvals, d_bids, d_out_id, d_out_val;
        codes.resize(size_t(kPaddedVocab) * (k / 8));
        params.resize(size_t(kPaddedVocab) * groups);
        upload(d_codes, codes, stream.handle);
        upload(d_params, params, stream.handle);
        upload(d_a, a, stream.handle);
        upload(d_sums, sums, stream.handle);
        d_logits.allocate(size_t(n) * sizeof(float));
        int num_blocks = (n + 3) / 4;
        d_bvals.allocate(size_t(num_blocks) * sizeof(float));
        d_bids.allocate(size_t(num_blocks) * sizeof(int32_t));
        d_out_id.allocate(sizeof(int32_t));
        d_out_val.allocate(sizeof(float));

        auto run_full = [&]() {
            hipLaunchKernelGGL(gemv, dim3(num_blocks), dim3(128), 0, stream.handle,
                               d_codes.as<uint32_t>(), d_params.as<Params>(), d_a.as<uint32_t>(),
                               d_sums.as<int32_t>(), sx, groups, d_logits.as<float>());
            hipLaunchKernelGGL(apply_softcap, dim3((n + 255) / 256), dim3(256), 0, stream.handle,
                               d_logits.as<float>(), size_t(n));
        };
        auto run_fused = [&]() {
            hipLaunchKernelGGL(lm_head_greedy_stage1, dim3(num_blocks), dim3(128), 0,
                               stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(),
                               d_a.as<uint32_t>(), d_sums.as<int32_t>(), sx, n, groups,
                               d_bvals.as<float>(), d_bids.as<int32_t>());
            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream.handle,
                               d_bvals.as<float>(), d_bids.as<int32_t>(), num_blocks,
                               d_out_id.as<int32_t>(), d_out_val.as<float>());
        };

        // Verify fused greedy ID and value match full logits argmax bit-for-bit.
        run_full();
        std::vector<float> h_logits(n);
        HIP(hipMemcpyAsync(h_logits.data(), d_logits.ptr, size_t(n) * sizeof(float),
                           hipMemcpyDeviceToHost, stream.handle));
        run_fused();
        int32_t fused_id = -1;
        float fused_val = 0;
        HIP(hipMemcpyAsync(&fused_id, d_out_id.ptr, sizeof(int32_t), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipMemcpyAsync(&fused_val, d_out_val.ptr, sizeof(float), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipStreamSynchronize(stream.handle));

        int32_t ref_id = 0;
        float ref_val = h_logits[0];
        for (int32_t i = 1; i < n; ++i) {
            if (h_logits[i] > ref_val) {
                ref_val = h_logits[i];
                ref_id = i;
            }
        }
        if (fused_id != ref_id || fused_val != ref_val)
            throw std::runtime_error("fused greedy mismatch: ref_id=" + std::to_string(ref_id) +
                                     " fused_id=" + std::to_string(fused_id));

        double full_p95 = 0, fused_p95 = 0;
        double full_p50 = measure_us(run_full, stream.handle, full_p95);
        double fused_p50 = measure_us(run_fused, stream.handle, fused_p95);
        // Check every real logit and each 16-row greedy winner, including
        // the last half-tile. Padding must never enter the vocabulary.
        Buffer scratch, d_sx;
        scratch.allocate(kRepackBytes);
        const std::vector<float> scale{sx};
        upload(d_sx, scale, stream.handle);
        repack_projection(stream.handle, d_codes.ptr, d_params.ptr, kPaddedVocab, k, scratch.ptr);
        launch_projection<kProjectionRows>(
            stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(), d_a.as<uint32_t>(),
            k / 4, d_sums.as<int32_t>(), groups, d_sx.as<float>(), 1, n, k, d_logits.as<float>(), n);
        hipLaunchKernelGGL(apply_softcap, dim3((n + 255) / 256), dim3(256), 0, stream.handle,
                           d_logits.as<float>(), size_t(n));
        auto run_tiled = [&]() {
            hipLaunchKernelGGL(tiled_lm_head_greedy_stage1, dim3(n / 16), dim3(128), 0,
                               stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(),
                               d_a.as<uint32_t>(), d_sums.as<int32_t>(), d_sx.as<float>(), n,
                               d_bvals.as<float>(), d_bids.as<int32_t>());
        };
        run_tiled();
        std::vector<float> packed(n), vals(n / 16);
        std::vector<int32_t> ids(n / 16);
        HIP(hipMemcpyAsync(packed.data(), d_logits.ptr, n * sizeof(float), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipMemcpyAsync(vals.data(), d_bvals.ptr, vals.size() * sizeof(float),
                           hipMemcpyDeviceToHost, stream.handle));
        HIP(hipMemcpyAsync(ids.data(), d_bids.ptr, ids.size() * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream.handle));
        HIP(hipStreamSynchronize(stream.handle));
        if (std::memcmp(packed.data(), h_logits.data(), n * sizeof(float)))
            throw std::runtime_error("packed logits mismatch");
        for (int b = 0; b < n / 16; ++b) {
            auto first = h_logits.begin() + 16 * b;
            auto best = std::max_element(first, first + 16);
            if (ids[b] != best - h_logits.begin() || std::memcmp(&vals[b], &*best, sizeof(float)))
                throw std::runtime_error("packed greedy mismatch at block " + std::to_string(b));
        }

        double tiled_p95 = 0;
        double tiled_p50 = measure_us(run_tiled, stream.handle, tiled_p95);
        // P20: compare sampled verify (16 rows), preserving every logit for Top-K.
        constexpr unsigned rows = 16;
        Buffer batched_a, batched_sums, scales, output;
        std::vector<int8_t> inputs(rows * k);
        std::vector<int32_t> sums16(rows * groups);
        for (unsigned i = 0; i < inputs.size(); ++i) {
            inputs[i] = int8_t(int(next_u32(rng) % 255u) - 127);
            sums16[i / 256] += inputs[i];
        }
        std::vector<float> scales16(rows, sx);
        upload(batched_a, inputs, stream.handle);
        upload(batched_sums, sums16, stream.handle);
        upload(scales, scales16, stream.handle);
        size_t count = size_t(rows) * n;
        output.allocate(count * sizeof(float));
        auto baseline = [&] {
            launch_projection<kProjectionRows>(
                stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(),
                batched_a.as<uint32_t>(), k / 4, batched_sums.as<int32_t>(), groups,
                scales.as<float>(), rows, n, k, output.as<float>(), n);
            hipLaunchKernelGGL(apply_softcap, dim3((count + 255) / 256), dim3(256), 0,
                               stream.handle, output.as<float>(), count);
        };
        auto candidate = gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true, SamplingStore>;
        auto fused_sampling = [&] {
            hipLaunchKernelGGL(candidate, dim3(n / 32), dim3(128), 0, stream.handle,
                               d_codes.as<uint32_t>(), d_params.as<Params>(), batched_a.as<uint32_t>(),
                               k / 4, batched_sums.as<int32_t>(), groups, scales.as<float>(), rows,
                               n, groups, output.as<float>(), n, SamplingStore{});
        };
        auto read_logits = [&] {
            std::vector<float> result(count);
            HIP(hipMemcpyAsync(result.data(), output.ptr, count * sizeof(float),
                               hipMemcpyDeviceToHost, stream.handle));
            HIP(hipStreamSynchronize(stream.handle));
            return result;
        };
        baseline();
        auto expected = read_logits();
        HIP(hipMemsetAsync(output.ptr, 0xff, count * sizeof(float), stream.handle));
        fused_sampling();
        auto got = read_logits();
        if (std::memcmp(expected.data(), got.data(), count * sizeof(float)))
            throw std::runtime_error("sampled verify softcap mismatch");
        int resident = 0, reference_resident = 0;
        HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident, candidate, 128, 0));
        auto linear = gemm_splitg_smallm<16, 32, 2, 4, 2, 3, 2, true>;
        HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&reference_resident, linear, 128, 0));
        double base95, candidate95;
        double base50 = measure_us(baseline, stream.handle, base95);
        double candidate50 = measure_us(fused_sampling, stream.handle, candidate95);
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"op\":\"lm_head_greedy\",\"mode\":\"grouped\",\"vocab\":" << n
                  << ",\"k\":" << k << ",\"ref_id\":" << ref_id << ",\"fused_id\":" << fused_id
                  << ",\"full_d2h_bytes\":" << (size_t(n) * sizeof(float))
                  << ",\"fused_d2h_bytes\":4"
                  << ",\"full_p50_us\":" << full_p50 << ",\"full_p95_us\":" << full_p95
                  << ",\"fused_p50_us\":" << fused_p50 << ",\"fused_p95_us\":" << fused_p95
                  << ",\"packed_stage1_p50_us\":" << tiled_p50
                  << ",\"packed_stage1_p95_us\":" << tiled_p95
                  << ",\"packed_logits_exact\":true"
                  << ",\"sampling_rows\":" << rows << ",\"sampling_exact\":true"
                  << ",\"baseline_p50_us\":" << base50 << ",\"baseline_p95_us\":" << base95
                  << ",\"candidate_p50_us\":" << candidate50 << ",\"candidate_p95_us\":" << candidate95
                  << ",\"baseline_max_blocks_per_cu\":" << reference_resident
                  << ",\"candidate_max_blocks_per_cu\":" << resident
                  << ",\"edge_cases\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

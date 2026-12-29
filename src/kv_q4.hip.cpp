#include "bench_stats.hpp"
#include "device.hpp"
#include "hip_bench.hpp"
#include "gqa_tile_q4.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace muse;

void reference_attention_decoded(const std::vector<float> &q, const std::vector<float> &k_dec,
                                 const std::vector<float> &v_dec,
                                 const std::vector<float> &qkvg, int pos,
                                 std::vector<float> &out) {
    out.assign(size_t(kNumQHeads) * kHeadDim, 0.0f);
    for (int h = 0; h < kNumQHeads; ++h) {
        int kv_h = h / (kNumQHeads / kNumKVHeads);
        const float *qh = q.data() + h * kHeadDim;
        std::vector<float> scores(size_t(pos + 1));
        float m_max = -INFINITY;
        for (int s = 0; s <= pos; ++s) {
            const float *kh = k_dec.data() + (size_t(s) * kNumKVHeads + kv_h) * kHeadDim;
            float dot = 0.0f;
            for (int d = 0; d < kHeadDim; ++d)
                dot += qh[d] * kh[d];
            float sc = dot * kInvSqrtHeadDim;
            scores[size_t(s)] = sc;
            m_max = std::max(m_max, sc);
        }
        float l_sum = 0.0f;
        std::vector<float> acc(kHeadDim, 0.0f);
        for (int s = 0; s <= pos; ++s) {
            float p = std::exp(scores[size_t(s)] - m_max);
            l_sum += p;
            const float *vh = v_dec.data() + (size_t(s) * kNumKVHeads + kv_h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d)
                acc[d] += p * vh[d];
        }
        const float *gate = qkvg.data() + 4096 + 512 + h * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
            float g = 1.0f / (1.0f + std::exp(-gate[d]));
            out[h * kHeadDim + d] = (acc[d] / l_sum) * g;
        }
    }
}
} // namespace

int main() {
    try {
        require_mi50();
        Stream stream;
        std::mt19937 rng(906);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        // 1. Exact GPU vs CPU bit check for qkv_norm_kv_write_global_q4 with canary guards
        constexpr int kTestTokens = 64;
        constexpr int kCanary = 16;
        std::vector<float> h_qkvg(size_t(kTestTokens) * kQkvgCols);
        for (float &v : h_qkvg)
            v = dist(rng);
        // Inject exact edge cases into token 0 V head 0 & 1 and token 1 K
        for (int d = 0; d < 32; ++d) {
            h_qkvg[4096 + 256 + d] = 0.0f;
            h_qkvg[4096 + 256 + 32 + d] = -2.0f;
            h_qkvg[4096 + 256 + 64 + d] = 3.0f;
        }
        h_qkvg[4096 + 256 + 96 + 0] = 0.0f;
        h_qkvg[4096 + 256 + 96 + 1] = 0.5f;
        h_qkvg[4096 + 256 + 96 + 2] = 1.5f;
        h_qkvg[4096 + 256 + 96 + 3] = 2.5f;
        h_qkvg[4096 + 256 + 96 + 4] = 15.0f;

        Buffer d_qkvg, d_q, d_k_guard, d_v_guard;
        upload(d_qkvg, h_qkvg, stream.handle);
        d_q.allocate(size_t(kTestTokens) * kNumQHeads * kHeadDim * sizeof(float));
        size_t q4_groups_total = size_t(kTestTokens) * kNumKVHeads * kKvQ4GroupsPerHead;
        std::vector<KvQ4Group> h_k_guard(q4_groups_total + 2 * kCanary);
        std::vector<KvQ4Group> h_v_guard(q4_groups_total + 2 * kCanary);
        KvQ4Group sentinel{};
        sentinel.codes[0] = sentinel.codes[1] = sentinel.codes[2] = sentinel.codes[3] = 0xA55A5AA5u;
        sentinel.scale_bits = 0x1234u;
        sentinel.offset_bits = 0x5678u;
        std::fill(h_k_guard.begin(), h_k_guard.end(), sentinel);
        std::fill(h_v_guard.begin(), h_v_guard.end(), sentinel);
        upload(d_k_guard, h_k_guard, stream.handle);
        upload(d_v_guard, h_v_guard, stream.handle);

        KvQ4Group *k_ptr = d_k_guard.as<KvQ4Group>() + kCanary;
        KvQ4Group *v_ptr = d_v_guard.as<KvQ4Group>() + kCanary;
        hipLaunchKernelGGL(qkv_norm_kv_write_global_q4, dim3(36, kTestTokens), dim3(64), 0,
                           stream.handle, d_qkvg.as<float>(), d_q.as<float>(), k_ptr, v_ptr, 0,
                           kTestTokens);
        HIP(hipGetLastError());

        std::vector<float> h_q(size_t(kTestTokens) * kNumQHeads * kHeadDim);
        HIP(hipMemcpyAsync(h_q.data(), d_q.ptr, h_q.size() * sizeof(float), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipMemcpyAsync(h_k_guard.data(), d_k_guard.ptr,
                           h_k_guard.size() * sizeof(KvQ4Group), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipMemcpyAsync(h_v_guard.data(), d_v_guard.ptr,
                           h_v_guard.size() * sizeof(KvQ4Group), hipMemcpyDeviceToHost,
                           stream.handle));
        HIP(hipStreamSynchronize(stream.handle));

        auto check_canary = [&](const std::vector<KvQ4Group> &buf) {
            for (int c = 0; c < kCanary; ++c) {
                auto eq = [&](const KvQ4Group &a, const KvQ4Group &b) {
                    return std::memcmp(&a, &b, sizeof(KvQ4Group)) == 0;
                };
                if (!eq(buf[size_t(c)], sentinel) ||
                    !eq(buf[buf.size() - 1 - size_t(c)], sentinel))
                    throw std::runtime_error("KV Q4 canary guard corrupted");
            }
        };
        check_canary(h_k_guard);
        check_canary(h_v_guard);

        int bit_mismatches = 0;
        for (int tok = 0; tok < kTestTokens; ++tok) {
            const float *row = h_qkvg.data() + size_t(tok) * kQkvgCols;
            for (int kv_h = 0; kv_h < kNumKVHeads; ++kv_h) {
                // CPU RMSNorm on K
                float k_norm[kHeadDim];
                float sq = 0.0f;
                const float *k_in = row + 4096 + kv_h * kHeadDim;
                for (int d = 0; d < 64; ++d)
                    sq += k_in[d] * k_in[d] + k_in[d + 64] * k_in[d + 64];
                float inv = 1.0f / std::sqrt(sq / float(kHeadDim) + 1e-5f);
                for (int d = 0; d < kHeadDim; ++d)
                    k_norm[d] = k_in[d] * inv;

                const float *v_in = row + 4096 + 256 + kv_h * kHeadDim;
                for (int g = 0; g < kKvQ4GroupsPerHead; ++g) {
                    KvQ4Group ref_k{}, ref_v{};
                    kv_q4_quantize_group(k_norm + g * 32, ref_k);
                    kv_q4_quantize_group(v_in + g * 32, ref_v);
                    size_t idx = kCanary + (size_t(tok) * kNumKVHeads + kv_h) * kKvQ4GroupsPerHead +
                                 size_t(g);
                    if (std::memcmp(&ref_k, &h_k_guard[idx], sizeof(KvQ4Group)) != 0)
                        ++bit_mismatches;
                    if (std::memcmp(&ref_v, &h_v_guard[idx], sizeof(KvQ4Group)) != 0)
                        ++bit_mismatches;
                }
            }
        }
        if (bit_mismatches != 0)
            throw std::runtime_error("GPU Q4 write bit mismatch count: " +
                                     std::to_string(bit_mismatches));

        // 2. Shared-KV GQA attention parity + benchmark (HeadsPerBlock = 1, 2, 4, 8)
        constexpr int kSampleTokens = 131072;
        size_t max_groups = size_t(kSampleTokens) * kNumKVHeads * kKvQ4GroupsPerHead;
        std::vector<KvQ4Group> h_bench_k(max_groups), h_bench_v(max_groups);
        std::vector<float> h_raw_k(size_t(kSampleTokens) * kNumKVHeads * kHeadDim);
        std::vector<float> h_raw_v(size_t(kSampleTokens) * kNumKVHeads * kHeadDim);
        std::vector<float> h_dec_k(size_t(kSampleTokens) * kNumKVHeads * kHeadDim);
        std::vector<float> h_dec_v(size_t(kSampleTokens) * kNumKVHeads * kHeadDim);
        for (size_t i = 0; i < h_raw_k.size(); ++i) {
            h_raw_k[i] = dist(rng);
            h_raw_v[i] = dist(rng);
        }
        for (size_t g = 0; g < max_groups; ++g) {
            kv_q4_quantize_group(&h_raw_k[g * 32], h_bench_k[g]);
            kv_q4_quantize_group(&h_raw_v[g * 32], h_bench_v[g]);
            kv_q4_dequantize_group(h_bench_k[g], &h_dec_k[g * 32]);
            kv_q4_dequantize_group(h_bench_v[g], &h_dec_v[g * 32]);
        }

        Buffer d_bk, d_bv, d_bq, d_bqkvg, d_bout, d_pm, d_pl, d_po;
        // Repeat the random cache on device to exercise the full 1M address range
        // without materializing another pair of 1 GiB decoded arrays on the host.
        auto repeat_cache = [&](Buffer &dst, const std::vector<KvQ4Group> &src) {
            constexpr int copies = max_context / kSampleTokens;
            static_assert(max_context % kSampleTokens == 0);
            size_t bytes = src.size() * sizeof(KvQ4Group);
            dst.allocate(copies * bytes);
            for (int i = 0; i < copies; ++i)
                HIP(hipMemcpyAsync(dst.as<KvQ4Group>() + i * src.size(), src.data(), bytes,
                                   hipMemcpyHostToDevice, stream.handle));
        };
        repeat_cache(d_bk, h_bench_k);
        repeat_cache(d_bv, h_bench_v);
        std::vector<float> h_bq(kNumQHeads * kHeadDim), h_bqkvg(kQkvgCols);
        for (float &v : h_bq)
            v = dist(rng);
        for (float &v : h_bqkvg)
            v = dist(rng);
        upload(d_bq, h_bq, stream.handle);
        upload(d_bqkvg, h_bqkvg, stream.handle);
        d_bout.allocate(kNumQHeads * kHeadDim * sizeof(float));
        int max_splits = adaptive_splits(max_context - 1, true).global;
        d_pm.allocate(size_t(kNumQHeads) * max_splits * sizeof(float));
        d_pl.allocate(size_t(kNumQHeads) * max_splits * sizeof(float));
        d_po.allocate(size_t(kNumQHeads) * max_splits * kHeadDim * sizeof(float));

        // Compare all split states before reduction, including short tails.
        for (int pos : {4096, 8191, 8192, 65535, 65536, kSampleTokens - 1,
                        kSampleTokens, 262143, 262144, max_context - 2, max_context - 1}) {
            int sp = adaptive_splits(pos, true).global;
            size_t count = size_t(kNumQHeads) * sp;
            auto partials = [&](auto kernel, int heads) {
                std::vector<float> result(count * (2 + kHeadDim));
                hipLaunchKernelGGL(kernel, dim3(kNumQHeads / heads, 1, sp), 64, 0, stream.handle,
                                   d_bq.as<float>(), d_bk.as<KvQ4Group>(), d_bv.as<KvQ4Group>(),
                                   d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, nullptr,
                                   max_context, false, sp);
                HIP(hipGetLastError());
                auto read = [&](Buffer &buf, size_t offset, size_t size) {
                    HIP(hipMemcpyAsync(result.data() + offset, buf.ptr, size * sizeof(float),
                                       hipMemcpyDeviceToHost, stream.handle));
                };
                read(d_pm, 0, count);
                read(d_pl, count, count);
                read(d_po, 2 * count, count * kHeadDim);
                HIP(hipStreamSynchronize(stream.handle));
                return result;
            };
            auto one = partials(wave_attention<KvQ4Group>, 1);
            auto pair = partials(wave_attention<KvQ4Group, 2>, 2);
            if (std::memcmp(one.data(), pair.data(), one.size() * sizeof(float)))
                throw std::runtime_error("paired Q4 attention differs at pos " + std::to_string(pos));
        }

        // Parity against decoded Q4 at a non-divisible split boundary.
        constexpr int kParityPos = 8192;
        std::vector<float> ref_dec_out, ref_raw_out, ref_half, ref_int8;
        {
            std::vector<float> k_sub(h_dec_k.begin(),
                                     h_dec_k.begin() + size_t(kParityPos + 1) * 256);
            std::vector<float> v_sub(h_dec_v.begin(),
                                     h_dec_v.begin() + size_t(kParityPos + 1) * 256);
            reference_attention_decoded(h_bq, k_sub, v_sub, h_bqkvg, kParityPos, ref_dec_out);

            std::vector<float> kr_sub(h_raw_k.begin(),
                                      h_raw_k.begin() + size_t(kParityPos + 1) * 256);
            std::vector<float> vr_sub(h_raw_v.begin(),
                                      h_raw_v.begin() + size_t(kParityPos + 1) * 256);
            reference_attention_decoded(h_bq, kr_sub, vr_sub, h_bqkvg, kParityPos, ref_raw_out);

            // Separate implementation errors from input rounding. Both experiments
            // round V to half, but only fdot2 rounds K after Q4 dequantization.
            auto half = [](float x) { return host_f16_to_f32(host_f32_to_f16_rtne(x)); };
            for (float &x : v_sub)
                x = half(x);
            auto query = h_bq;
            for (size_t base = 0; base < query.size(); base += kKvQ4GroupSize) {
                float peak = 0;
                for (int i = 0; i < kKvQ4GroupSize; ++i)
                    peak = std::max(peak, std::abs(query[base + i]));
                float inv = peak > 0 ? 127.0f / peak : 0;
                for (int i = 0; i < kKvQ4GroupSize; ++i)
                    query[base + i] = std::nearbyint(query[base + i] * inv) * (peak / 127.0f);
            }
            reference_attention_decoded(query, k_sub, v_sub, h_bqkvg, kParityPos, ref_int8);
            constexpr float factor = kInvSqrtHeadDim * 1.44269504089f;
            for (size_t i = 0; i < query.size(); ++i)
                query[i] = half(h_bq[i] * factor) / factor;
            for (float &x : k_sub)
                x = half(x);
            reference_attention_decoded(query, k_sub, v_sub, h_bqkvg, kParityPos, ref_half);
        }
        auto quant_err = error(ref_dec_out, ref_raw_out);

        Event ev0, ev1;
        enum class Mode { Legacy, Wave, Half, Int8 };
        auto run_bench = [&](int heads_per_block, int ctx_len, Mode mode) {
            if ((mode == Mode::Int8 && heads_per_block != 16) ||
                (mode == Mode::Half && heads_per_block != 8 && heads_per_block != 16))
                throw std::invalid_argument("invalid tiled Q4 benchmark geometry");
            int pos = ctx_len - 1;
            int splits = adaptive_splits(pos, true).global;
            bool wave = mode == Mode::Wave;
            bool tiled = mode == Mode::Half || mode == Mode::Int8;
            auto launch = [&](int pos, int splits, Mode variant) {
                dim3 g(kNumQHeads / heads_per_block, 1, splits);
                if (variant == Mode::Half || variant == Mode::Int8) {
                    auto kernel = variant == Mode::Int8 ? gqa_tile_attention_q4<16, true>
                                  : heads_per_block == 8 ? gqa_tile_attention_q4<8>
                                                         : gqa_tile_attention_q4<16>;
                    hipLaunchKernelGGL(kernel, g, heads_per_block * 16, 0, stream.handle,
                                       d_bq.as<float>(), d_bk.as<KvQ4Group>(), d_bv.as<KvQ4Group>(),
                                       d_pm.as<float>(), d_pl.as<float>(), d_po.as<float>(), pos, splits);
                } else if (variant == Mode::Wave) {
                    launch_wave_attention(stream.handle, d_bq.as<float>(), d_bk.as<KvQ4Group>(),
                                          d_bv.as<KvQ4Group>(), d_pm.as<float>(), d_pl.as<float>(),
                                          d_po.as<float>(), pos, nullptr, max_context, false, splits);
                } else {
                    auto kernel = heads_per_block == 1 ? attention_global_q4<1>
                                  : heads_per_block == 2 ? attention_global_q4<2>
                                  : heads_per_block == 4 ? attention_global_q4<4>
                                                         : attention_global_q4<8>;
                    const float *gate = splits == 1 ? d_bqkvg.as<float>() : nullptr;
                    hipLaunchKernelGGL(kernel, g, heads_per_block * 64, 0, stream.handle, d_bq.as<float>(),
                                       d_bk.as<KvQ4Group>(), d_bv.as<KvQ4Group>(), gate,
                                       d_bout.as<float>(), d_pm.as<float>(), d_pl.as<float>(),
                                       d_po.as<float>(), pos, 1, max_context, splits);
                }
                if (splits > 1) {
                    hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, 1), kHeadDim, 0,
                                       stream.handle, d_pm.as<float>(), d_pl.as<float>(),
                                       d_po.as<float>(), d_bqkvg.as<float>(), d_bout.as<float>(), 1,
                                       splits);
                }
            };

            auto read_output = [&]() {
                HIP(hipGetLastError());
                std::vector<float> out(kNumQHeads * kHeadDim);
                HIP(hipMemcpyAsync(out.data(), d_bout.ptr, out.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream.handle));
                HIP(hipStreamSynchronize(stream.handle));
                return out;
            };

            // CPU reference at an odd split boundary. Measure the lossy candidates
            // separately so their drift cannot relax the runtime parity gate.
            launch(kParityPos, adaptive_splits(kParityPos, true).global, mode);
            auto parity = read_output();
            auto kerr = error(parity, ref_dec_out);
            const auto &expected = mode == Mode::Half ? ref_half
                                   : mode == Mode::Int8 ? ref_int8 : ref_dec_out;
            auto arithmetic = error(parity, expected);
            if (arithmetic.rel_l2 > 1e-5)
                throw std::runtime_error("attention_global_q4 kernel mismatch");

            // Use a fresh reference for this length, independent of benchmark order.
            launch(pos, splits, Mode::Wave);
            auto wave_output = read_output();
            auto launch_once = [&]() { launch(pos, splits, mode); };
            launch_once();
            auto actual = read_output();
            auto drift = error(actual, wave_output);
            // Sequential FP32 online-softmax (attention_global_q4) vs 8-subgroup wave
            // accumulation drifts linearly with keys/split (~3.3e-9 * keys_per_split).
            const int keys_per_split = (ctx_len + splits - 1) / splits;
            const double drift_tol = std::max(1e-5, double(keys_per_split) * 5e-9);
            if (!tiled && drift.rel_l2 > drift_tol)
                throw std::runtime_error("Q4 mismatch at length " + std::to_string(ctx_len) +
                                         " (rel_l2=" + std::to_string(drift.rel_l2) +
                                         ", tol=" + std::to_string(drift_tol) + ")");

            for (int w = 0; w < 4; ++w)
                launch_once();
            HIP(hipStreamSynchronize(stream.handle));
            std::vector<double> us;
            for (int r = 0; r < 30; ++r) {
                HIP(hipEventRecord(ev0.handle, stream.handle));
                launch_once();
                HIP(hipEventRecord(ev1.handle, stream.handle));
                HIP(hipEventSynchronize(ev1.handle));
                float ms = 0.0f;
                HIP(hipEventElapsedTime(&ms, ev0.handle, ev1.handle));
                us.push_back(double(ms) * 1000.0);
            }
            auto st = timing(us);
            // Logical Q4 KV bytes read by 16 Q heads sharing KV (2*(K+V) groups = 320 B/tok)
            double kv_bytes = double(ctx_len) * (2.0 * double(kKvQ4BytesPerTokenKV)) *
                              (double(kNumQHeads / heads_per_block) / double(kNumKVHeads));
            double gbps = kv_bytes / (st.p50 * 1e3);
            std::cout << std::setprecision(6)
                      << "{\"kv_q4_write_bit_mismatches\":0,\"canary_ok\":true"
                      << ",\"wave\":" << wave << ",\"heads_per_block\":" << heads_per_block
                      << ",\"fdot2\":" << (mode == Mode::Half)
                      << ",\"sdot4\":" << (mode == Mode::Int8)
                      << ",\"parity_ctx_len\":" << kParityPos + 1
                      << ",\"arithmetic_rel_l2\":" << std::scientific << arithmetic.rel_l2
                      << ",\"vs_wave_rel_l2\":" << std::scientific << drift.rel_l2
                      << ",\"ctx_len\":" << ctx_len << ",\"splits\":" << splits
                      << ",\"quant_rel_l2\":" << quant_err.rel_l2
                      << ",\"kernel_rel_l2\":" << std::scientific << kerr.rel_l2 << std::fixed
                      << ",\"bytes_read\":" << size_t(kv_bytes) << ",\"p50_us\":" << st.p50
                      << ",\"p95_us\":" << st.p95 << ",\"gb_s\":" << gbps << "}\n";
        };

        for (int ctx : {2048, 8192, 65536, 65537, 131072, max_context}) {
            run_bench(q4_heads_per_wave(adaptive_splits(ctx - 1, true).global), ctx, Mode::Wave);
            if (ctx != 65537)
                for (int hpb : {1, 2, 4, 8})
                    run_bench(hpb, ctx, Mode::Legacy);
            if (ctx >= 8192) {
                run_bench(8, ctx, Mode::Half);
                run_bench(16, ctx, Mode::Half);
            }
            if (ctx >= 65536)
                run_bench(16, ctx, Mode::Int8);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "muse-kv-q4 error: " << e.what() << '\n';
        return 1;
    }
}

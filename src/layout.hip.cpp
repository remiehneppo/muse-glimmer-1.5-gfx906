#include "bench_stats.hpp"
#include "gemv.hpp"
#include "hip_bench.hpp"
#include "lm_head_kernels.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace muse;

constexpr unsigned kWarmup = 6;
constexpr unsigned kRepeats = 40;

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template <unsigned Lanes, unsigned Groups>
__global__ void tiled_gemv_split(const uint32_t *codes, const _Float16 *scales,
                                 const _Float16 *offsets, const uint32_t *a, const int32_t *sums,
                                 float sx, float *out) {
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
        size_t j = size_t(row) * Groups + group;
        float value = (dot + sums[group] * float(offsets[j])) * float(scales[j]);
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
        out[row] = total * sx;
}

__global__ void embed_lookup_norm_split(const uint32_t *codes, const _Float16 *scales,
                                        const _Float16 *offsets, const int32_t *ids, int m, int k,
                                        float *out) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    if (tok >= m)
        return;
    int id = ids[tok];
    int groups = k / 256;
    float *dst = out + size_t(tok) * k;

    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        size_t j = size_t(id) * groups + g;
        float s = float(scales[j]);
        float o = float(offsets[j]);
        int w_idx = tid / 8;
        int sub = tid % 8;
        uint32_t word = codes[j * 32 + w_idx];
        int q = (word >> (8 * (sub % 4) + 4 * (sub / 4))) & 15;
        float val = lm_round_bf16((q + o) * s);
        dst[g * 256 + tid] = val;
        sq += val * val;
    }

    __shared__ float wave_sq[4];
    for (int d = 32; d; d /= 2)
        sq += __shfl_down(sq, d, 64);
    if ((tid % 64) == 0)
        wave_sq[tid / 64] = sq;
    __syncthreads();
    if (tid == 0)
        wave_sq[0] = rsqrtf((wave_sq[0] + wave_sq[1] + wave_sq[2] + wave_sq[3]) / float(k) + 1e-5f);
    __syncthreads();
    float inv_rms = wave_sq[0];

    for (int g = 0; g < groups; ++g)
        dst[g * 256 + tid] *= inv_rms;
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

template <class Fn>
double measure_upload_ms(const void *src, void *dst, size_t bytes, Fn &&copy_fn,
                         hipStream_t stream, double &p95_ms) {
    // 2 warmups, 10 timed uploads
    for (int i = 0; i < 2; ++i)
        copy_fn(src, dst, bytes, stream);
    HIP(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(10);
    Event s, e;
    for (int i = 0; i < 10; ++i) {
        HIP(hipEventRecord(s.handle, stream));
        copy_fn(src, dst, bytes, stream);
        HIP(hipEventRecord(e.handle, stream));
        HIP(hipEventSynchronize(e.handle));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, s.handle, e.handle));
        samples.push_back(double(ms));
    }
    auto t = timing(samples);
    p95_ms = t.p95;
    return t.p50;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: muse-layout <head.bin>");
        require_mi50();
        GemvInput head(argv[1]);
        if (head.n != 202048 || head.k != 6656)
            throw std::runtime_error("expected head shape 202048x6656");

        const size_t n = head.n;
        const size_t k = head.k;
        const size_t groups = k / 256;
        const size_t codes_bytes = head.codes.size() * sizeof(uint32_t);
        const size_t meta_bytes = head.params.size() * sizeof(Params);
        const size_t total_v1_bytes = codes_bytes + meta_bytes;
        const size_t split_extra_bytes = meta_bytes; // separate scales + offsets retaining v1

        // Build row_split_meta and group_major representations on host.
        std::vector<_Float16> scales(n * groups), offsets(n * groups);
        for (size_t i = 0; i < n * groups; ++i) {
            scales[i] = head.params[i].scale;
            offsets[i] = head.params[i].offset;
        }
        std::vector<uint32_t> gm_codes(head.codes.size());
        std::vector<Params> gm_params(head.params.size());
        for (size_t r = 0; r < n; ++r) {
            for (size_t g = 0; g < groups; ++g) {
                gm_params[g * n + r] = head.params[r * groups + g];
                const uint32_t *src = &head.codes[(r * groups + g) * 32];
                uint32_t *dst = &gm_codes[(g * n + r) * 32];
                std::copy(src, src + 32, dst);
            }
        }

        Stream stream;
        Buffer d_codes, d_params, d_scales, d_offsets;
        Buffer d_a, d_sums, d_out_v1, d_out_split, d_ids, d_emb_v1, d_emb_split;

        d_codes.allocate(codes_bytes);
        d_params.allocate(meta_bytes);
        d_scales.allocate(scales.size() * sizeof(_Float16));
        d_offsets.allocate(offsets.size() * sizeof(_Float16));

        auto h2d = [](const void *src, void *dst, size_t bytes, hipStream_t st) {
            HIP(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st));
        };

        // 1. Measure H2D upload latency & GB/s.
        double up_v1_p95_ms = 0;
        double up_v1_p50_ms = measure_upload_ms(
            head.codes.data(), d_codes.ptr, codes_bytes,
            [&](const void *, void *, size_t, hipStream_t st) {
                h2d(head.codes.data(), d_codes.ptr, codes_bytes, st);
                h2d(head.params.data(), d_params.ptr, meta_bytes, st);
            },
            stream.handle, up_v1_p95_ms);

        double up_split_p95_ms = 0;
        double up_split_p50_ms = measure_upload_ms(
            head.codes.data(), d_codes.ptr, codes_bytes,
            [&](const void *, void *, size_t, hipStream_t st) {
                h2d(head.codes.data(), d_codes.ptr, codes_bytes, st);
                h2d(scales.data(), d_scales.ptr, scales.size() * sizeof(_Float16), st);
                h2d(offsets.data(), d_offsets.ptr, offsets.size() * sizeof(_Float16), st);
            },
            stream.handle, up_split_p95_ms);

        double up_gm_p95_ms = 0;
        double up_gm_p50_ms = 0;
        {
            Buffer d_gm_codes, d_gm_params;
            d_gm_codes.allocate(codes_bytes);
            d_gm_params.allocate(meta_bytes);
            up_gm_p50_ms = measure_upload_ms(
                gm_codes.data(), d_gm_codes.ptr, codes_bytes,
                [&](const void *, void *, size_t, hipStream_t st) {
                    h2d(gm_codes.data(), d_gm_codes.ptr, codes_bytes, st);
                    h2d(gm_params.data(), d_gm_params.ptr, meta_bytes, st);
                },
                stream.handle, up_gm_p95_ms);
        }

        // 2. Embedding lookup (256 random token IDs, seed 906) bit-exact check + timing.
        uint32_t rng = 906u;
        const int emb_count = 256;
        std::vector<int32_t> h_ids(emb_count);
        for (int i = 0; i < emb_count; ++i)
            h_ids[i] = int32_t(next_u32(rng) % n);
        upload(d_ids, h_ids, stream.handle);
        d_emb_v1.allocate(size_t(emb_count) * k * sizeof(float));
        d_emb_split.allocate(size_t(emb_count) * k * sizeof(float));

        auto launch_emb_v1 = [&]() {
            hipLaunchKernelGGL(embed_lookup_norm, dim3(emb_count), dim3(256), 0, stream.handle,
                               d_codes.as<uint32_t>(), d_params.as<Params>(), d_ids.as<int32_t>(),
                               emb_count, int(k), d_emb_v1.as<float>());
        };
        auto launch_emb_split = [&]() {
            hipLaunchKernelGGL(embed_lookup_norm_split, dim3(emb_count), dim3(256), 0,
                               stream.handle, d_codes.as<uint32_t>(), d_scales.as<_Float16>(),
                               d_offsets.as<_Float16>(), d_ids.as<int32_t>(), emb_count, int(k),
                               d_emb_split.as<float>());
        };

        launch_emb_v1();
        launch_emb_split();
        HIP(hipStreamSynchronize(stream.handle));
        std::vector<float> h_emb_v1(size_t(emb_count) * k), h_emb_split(size_t(emb_count) * k);
        HIP(hipMemcpy(h_emb_v1.data(), d_emb_v1.ptr, h_emb_v1.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        HIP(hipMemcpy(h_emb_split.data(), d_emb_split.ptr, h_emb_split.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        bool emb_exact = (h_emb_v1 == h_emb_split);
        if (!emb_exact)
            throw std::runtime_error("embedding lookup mismatch between v1 and split meta");

        double emb_v1_p95 = 0, emb_split_p95 = 0;
        double emb_v1_p50 = measure_us(launch_emb_v1, stream.handle, emb_v1_p95);
        double emb_split_p50 = measure_us(launch_emb_split, stream.handle, emb_split_p95);

        // 3. Full vocab scan (M=1, tiled_gemv<8, 26>) bit-exact check + timing.
        upload(d_a, head.a, stream.handle);
        upload(d_sums, head.sums, stream.handle);
        d_out_v1.allocate(n * sizeof(float));
        d_out_split.allocate(n * sizeof(float));

        dim3 grid(unsigned(n / 16));
        auto launch_scan_v1 = [&]() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv<8, 26>), grid, dim3(128), 0,
                               stream.handle, d_codes.as<uint32_t>(), d_params.as<Params>(),
                               d_a.as<uint32_t>(), d_sums.as<int32_t>(), head.sx,
                               d_out_v1.as<float>());
        };
        auto launch_scan_split = [&]() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(tiled_gemv_split<8, 26>), grid, dim3(128), 0,
                               stream.handle, d_codes.as<uint32_t>(), d_scales.as<_Float16>(),
                               d_offsets.as<_Float16>(), d_a.as<uint32_t>(), d_sums.as<int32_t>(),
                               head.sx, d_out_split.as<float>());
        };

        launch_scan_v1();
        launch_scan_split();
        HIP(hipStreamSynchronize(stream.handle));
        std::vector<float> h_out_v1(n), h_out_split(n);
        HIP(hipMemcpy(h_out_v1.data(), d_out_v1.ptr, n * sizeof(float), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(h_out_split.data(), d_out_split.ptr, n * sizeof(float), hipMemcpyDeviceToHost));
        bool scan_exact = (h_out_v1 == h_out_split);
        if (!scan_exact)
            throw std::runtime_error("vocab scan mismatch between v1 and split meta");

        double scan_v1_p95 = 0, scan_split_p95 = 0;
        double scan_v1_p50 = measure_us(launch_scan_v1, stream.handle, scan_v1_p95);
        double scan_split_p50 = measure_us(launch_scan_split, stream.handle, scan_split_p95);

        std::cout << std::fixed << std::setprecision(3) << "{\n"
                  << "  \"op\": \"head_and_embed_layout\",\n"
                  << "  \"revision\": \"" << MUSE_REVISION << "\",\n"
                  << "  \"n\": " << n << ", \"k\": " << k << ",\n"
                  << "  \"codes_bytes\": " << codes_bytes << ",\n"
                  << "  \"meta_bytes\": " << meta_bytes << ",\n"
                  << "  \"v1_bytes\": " << total_v1_bytes << ",\n"
                  << "  \"extra_bytes_split_meta_shared_codes\": " << split_extra_bytes << ",\n"
                  << "  \"extra_bytes_group_major\": " << total_v1_bytes << ",\n"
                  << "  \"upload\": {\n"
                  << "    \"row_interleaved_p50_ms\": " << up_v1_p50_ms
                  << ", \"row_interleaved_p95_ms\": " << up_v1_p95_ms
                  << ", \"row_interleaved_GB_s\": " << (double(total_v1_bytes) / (up_v1_p50_ms * 1e6))
                  << ",\n"
                  << "    \"row_split_meta_p50_ms\": " << up_split_p50_ms
                  << ", \"row_split_meta_p95_ms\": " << up_split_p95_ms
                  << ", \"row_split_meta_GB_s\": " << (double(total_v1_bytes) / (up_split_p50_ms * 1e6))
                  << ",\n"
                  << "    \"group_major_p50_ms\": " << up_gm_p50_ms
                  << ", \"group_major_p95_ms\": " << up_gm_p95_ms
                  << ", \"group_major_GB_s\": " << (double(total_v1_bytes) / (up_gm_p50_ms * 1e6))
                  << "\n  },\n"
                  << "  \"embed_256_lookup\": {\n"
                  << "    \"bit_exact\": " << (emb_exact ? "true" : "false") << ",\n"
                  << "    \"row_interleaved_p50_us\": " << emb_v1_p50
                  << ", \"row_interleaved_p95_us\": " << emb_v1_p95 << ",\n"
                  << "    \"row_split_meta_p50_us\": " << emb_split_p50
                  << ", \"row_split_meta_p95_us\": " << emb_split_p95 << "\n  },\n"
                  << "  \"vocab_scan_m1\": {\n"
                  << "    \"bit_exact\": " << (scan_exact ? "true" : "false") << ",\n"
                  << "    \"row_interleaved_p50_us\": " << scan_v1_p50
                  << ", \"row_interleaved_p95_us\": " << scan_v1_p95 << ",\n"
                  << "    \"row_split_meta_p50_us\": " << scan_split_p50
                  << ", \"row_split_meta_p95_us\": " << scan_split_p95 << "\n  },\n"
                  << "  \"decision\": \"keep single-copy mi50-v1 row_interleaved\"\n"
                  << "}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

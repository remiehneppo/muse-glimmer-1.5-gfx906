#include "attention_kernels.hpp"
#include "hip_bench.hpp"
#include "norm_a8.hpp"
#include "norm_case.hpp"

namespace {
using namespace muse;

template <bool Max> __device__ float reduce(float *shared, float value) {
    unsigned t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d)
            shared[t] = Max ? fmaxf(shared[t], shared[t + d]) : shared[t] + shared[t + d];
        __syncthreads();
    }
    float result = shared[0];
    __syncthreads();
    return result;
}

enum Stage { Norm, Quant, Fused };
template <Stage stage>
__global__ void process(const float *x, const float *w, unsigned k, float eps, bool centered,
                        float *y, float *scale, int8_t *codes, int32_t *sums) {
    __shared__ float shared[threads];
    unsigned t = threadIdx.x;
    float peak = 0;
    if constexpr (stage != Quant) {
        float sum = 0;
        for (unsigned i = t; i < k; i += threads)
            sum += x[i] * x[i];
        float denom = sqrtf(reduce<false>(shared, sum) / k + eps);
        for (unsigned i = t; i < k; i += threads) {
            float z = (x[i] / denom) * (centered ? 1.f + w[i] : w[i]);
            y[i] = z;
            peak = fmaxf(peak, fabsf(z));
        }
    } else {
        for (unsigned i = t; i < k; i += threads)
            peak = fmaxf(peak, fabsf(y[i]));
    }
    if constexpr (stage != Norm) {
        float sx = a8_scale(reduce<true>(shared, peak));
        if (!t)
            *scale = sx;
        unsigned lane = t % 64;
        for (unsigned g = t / 64; g < k / 256; g += threads / 64) {
            int sum = 0;
            for (unsigned j = 0; j < 256; j += 64) {
                unsigned i = 256 * g + j + lane;
                codes[i] = a8_code(y[i], sx);
                sum += codes[i];
            }
            for (unsigned d = 32; d > 0; d >>= 1)
                sum += __shfl_down(sum, d, 64);
            if (!lane)
                sums[g] = sum;
        }
    }
}

void check_attention_a8(hipStream_t stream) {
    constexpr int k = 4096, m = 3, groups = k / 256;
    std::vector<float> input(m * k);
    for (int i = k; i < m * k; ++i)
        input[i] = float(i * 73 % 257 - 128) / 32;
    input[2 * k - 1] = -9.0f;
    input[2 * k] = 5.0f;
    Buffer x, sx, codes, sums;
    upload(x, input, stream);
    sx.allocate(m * sizeof(float));
    codes.allocate(m * k);
    sums.allocate(m * groups * sizeof(int32_t));
    hipLaunchKernelGGL(attention_a8, m, kAttentionA8Threads, 0, stream, x.as<float>(), sx.as<float>(),
                       codes.as<int8_t>(), sums.as<int32_t>());
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(stream));
    for (int row = 0; row < m; ++row) {
        Activation ref(k), out(k);
        std::copy_n(input.data() + row * k, k, ref.norm.data());
        ref.quantize();
        HIP(hipMemcpy(&out.scale, sx.as<float>() + row, sizeof(float), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(out.codes.data(), codes.as<int8_t>() + row * k, k, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(out.sums.data(), sums.as<int32_t>() + row * groups, groups * sizeof(int32_t),
                      hipMemcpyDeviceToHost));
        out.compare(ref);
    }
}

void check_attention_reduce_a8(hipStream_t stream) {
    constexpr int splits = kFusedSplits;
    constexpr int m = 3, k = kNumQHeads * kHeadDim;
    const int parts = m * kNumQHeads * splits;
    std::vector<float> pm(parts), pl(parts), po(parts * kHeadDim), gate(m * kQkvgCols);
    for (int i = 0; i < parts; ++i) {
        bool empty = i % splits != 0 && i % 3 == 0;
        pm[i] = empty ? -INFINITY : float(i * 73 % 257 - 128) / 23;
        pl[i] = empty ? 0.f : float(1 + i % 11);
        for (int j = 0; j < kHeadDim; ++j)
            po[i * kHeadDim + j] = empty ? 0.f : float((i * 31 + j * 67) % 193 - 96) / 13;
    }
    for (int i = 0; i < int(gate.size()); ++i)
        gate[i] = float(i * 59 % 97 - 48) / 8;
    Buffer maxima, lengths, values, qkvg, gated, codes, sums, scales;
    upload(maxima, pm, stream);
    upload(lengths, pl, stream);
    upload(values, po, stream);
    upload(qkvg, gate, stream);
    gated.allocate(m * k * sizeof(float));
    codes.allocate(m * k);
    sums.allocate(m * k / 256 * sizeof(int32_t));
    scales.allocate(m * sizeof(float));
    auto run = [&](bool fused) {
        HIP(hipMemsetAsync(codes.ptr, 0x80, m * k, stream));
        HIP(hipMemsetAsync(sums.ptr, 0x80, m * k / 256 * sizeof(int32_t), stream));
        HIP(hipMemsetAsync(scales.ptr, 0xff, m * sizeof(float), stream));
        if (fused) {
            hipLaunchKernelGGL(attention_reduce_a8, m, kAttentionA8Threads, 0, stream,
                               maxima.as<float>(), lengths.as<float>(), values.as<float>(),
                               qkvg.as<float>(), scales.as<float>(), codes.as<int8_t>(),
                               sums.as<int32_t>());
        } else {
            hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0, stream,
                               maxima.as<float>(), lengths.as<float>(), values.as<float>(),
                               qkvg.as<float>(), gated.as<float>(), m, splits);
            hipLaunchKernelGGL(attention_a8, m, kAttentionA8Threads, 0, stream, gated.as<float>(),
                               scales.as<float>(), codes.as<int8_t>(), sums.as<int32_t>());
        }
        HIP(hipGetLastError());
        std::vector<uint8_t> bytes(m * (k + k / 256 * sizeof(int32_t) + sizeof(float)));
        HIP(hipMemcpyAsync(bytes.data(), codes.ptr, m * k, hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(bytes.data() + m * k, sums.ptr, m * k / 256 * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(bytes.data() + bytes.size() - m * sizeof(float), scales.ptr,
                           m * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        return bytes;
    };
    if (run(false) != run(true))
        throw std::runtime_error("split-K A8 mismatch for " + std::to_string(splits) + " splits");
}

void check_post_norm(hipStream_t stream, bool centered) {
    constexpr int k = 6656, m = 3, groups = k / 256;
    std::vector<float> input(m * k), residual(m * k), weight(k);
    for (int i = 0; i < m * k; ++i) {
        input[i] = i < k ? 0.0f : float(i * 31 % 119 - 59) / 32;
        residual[i] = i < k ? 0.0f : float(i * 73 % 155 - 77) / 16;
        weight[i % k] = float(i * 59 % 255 - 127) / 128;
    }
    Buffer x, w, res, y, sx, codes, sums;
    upload(x, input, stream);
    upload(w, weight, stream);
    upload(res, residual, stream);
    y.allocate(m * k * sizeof(float));
    sx.allocate(m * sizeof(float));
    codes.allocate(m * k);
    sums.allocate(m * groups * sizeof(int32_t));
    auto run = [&](bool fused) {
        HIP(hipMemcpyAsync(res.ptr, residual.data(), m * k * sizeof(float), hipMemcpyHostToDevice,
                           stream));
        HIP(hipMemsetAsync(codes.ptr, 0x80, m * k, stream));
        HIP(hipMemsetAsync(sums.ptr, 0x80, m * groups * sizeof(int32_t), stream));
        HIP(hipMemsetAsync(sx.ptr, 0xff, m * sizeof(float), stream));
        if (fused) {
            hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, m, kNormThreads, 0, stream,
                               x.as<float>(), w.as<float>(), res.as<float>(), w.as<float>(), m, 1e-8f,
                               1e-5f, centered, sx.as<float>(), codes.as<int8_t>(), sums.as<int32_t>());
        } else {
            hipLaunchKernelGGL(batched_post_norm_residual, m, 256, 0, stream, x.as<float>(),
                               w.as<float>(), res.as<float>(), m, k, 1e-8f, true);
            hipLaunchKernelGGL(batched_rmsnorm_a8, m, 256, 0, stream, res.as<float>(), w.as<float>(), m,
                               k, 1e-5f, centered, y.as<float>(), sx.as<float>(), codes.as<int8_t>(),
                               sums.as<int32_t>());
        }
        std::vector<uint8_t> bytes(m *
                                   (k * sizeof(float) + sizeof(float) + k + groups * sizeof(int32_t)));
        size_t offset = 0;
        auto read = [&](Buffer &buf, size_t n) {
            HIP(hipMemcpyAsync(bytes.data() + offset, buf.ptr, n, hipMemcpyDeviceToHost, stream));
            offset += n;
        };
        read(res, m * k * sizeof(float));
        read(sx, m * sizeof(float));
        read(codes, m * k);
        read(sums, m * groups * sizeof(int32_t));
        HIP(hipStreamSynchronize(stream));
        return bytes;
    };
    if (run(false) != run(true))
        throw std::runtime_error("fused post-norm/A8 differs from separate kernels");
}

void check(const NormCase &c, hipStream_t stream, std::ostream &log) {
    Buffer x, w, y, sx, codes, sums;
    upload(x, c.x, stream);
    upload(w, c.w, stream);
    upload(y, c.ref.norm, stream);
    sx.allocate(sizeof(float));
    codes.allocate(c.k);
    sums.allocate(c.k / 256 * sizeof(int32_t));
    auto launch = [&]<Stage stage>() {
        process<stage><<<1, threads, 0, stream>>>(x.as<float>(), w.as<float>(), c.k, c.eps,
            c.centered, y.as<float>(), sx.as<float>(), codes.as<int8_t>(), sums.as<int32_t>());
        HIP(hipGetLastError());
    };
    auto run = [&](bool fused) {
        if (fused)
            launch.template operator()<Fused>();
        else {
            launch.template operator()<Norm>();
            launch.template operator()<Quant>();
        }
    };
    auto read = [&]() {
        Activation out(c.k);
        HIP(hipMemcpyAsync(out.norm.data(), y.ptr, c.k * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(&out.scale, sx.ptr, sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(out.codes.data(), codes.ptr, c.k, hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(out.sums.data(), sums.ptr, c.k / 256 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        return out;
    };
    auto clear = [&]() {
        HIP(hipMemsetAsync(y.ptr, 0xff, c.k * sizeof(float), stream));
        HIP(hipMemsetAsync(sx.ptr, 0xff, sizeof(float), stream));
        HIP(hipMemsetAsync(codes.ptr, 0x80, c.k, stream));
        HIP(hipMemsetAsync(sums.ptr, 0x80, c.k / 256 * sizeof(int32_t), stream));
    };
    launch.template operator()<Quant>();
    read().compare(c.ref);
    clear();
    run(false);
    auto split = read();
    c.report(split, log);
    clear();
    run(true);
    auto fused = read();
    fused.compare(split);
    if (fused.norm != split.norm)
        throw std::runtime_error("fused norm differs from split");
    if (!c.measure)
        return;
    Event start, stop;
    std::array<std::vector<double>, 2> times;
    for (int i = 0; i < 12; ++i)
        run(i % 2);
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < 60; ++i)
        for (int j = 0; j < 2; ++j) {
            int mode = (i + j) % 2;
            HIP(hipEventRecord(start.handle, stream));
            run(mode);
            HIP(hipEventRecord(stop.handle, stream));
            HIP(hipEventSynchronize(stop.handle));
            float ms;
            HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
            times[mode].push_back(1000. * ms);
        }
    auto a = timing(times[0]), b = timing(times[1]);
    log << ",\"split_p50_us\":" << a.p50 << ",\"split_p95_us\":" << a.p95
        << ",\"fused_p50_us\":" << b.p50 << ",\"fused_p95_us\":" << b.p95;
}
} // namespace

int main() try {
    require_mi50();
    Stream stream;
    check_attention_a8(stream.handle);
    check_attention_reduce_a8(stream.handle);
    check_post_norm(stream.handle, true);
    check_post_norm(stream.handle, false);
    cases([&](const NormCase &c, std::ostream &log) { check(c, stream.handle, log); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

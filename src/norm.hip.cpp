#include "engine_kernels.hpp"
#include "norm_kernels.hpp"

namespace {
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
    check_post_norm(stream.handle, true);
    check_post_norm(stream.handle, false);
    cases([&](const NormCase &c, std::ostream &log) { check(c, stream.handle, log); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

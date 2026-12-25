#include "hip_bench.hpp"
#include "norm_case.hpp"

using namespace muse;
namespace {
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
            for (unsigned d = 32; d; d /= 2)
                sum += __shfl_down(sum, d, 64);
            if (!lane)
                sums[g] = sum;
        }
    }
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
    cases([&](const NormCase &c, std::ostream &log) { check(c, stream.handle, log); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

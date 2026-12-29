#include "hip_bench.hpp"
#include "swiglu.hpp"
#include "swiglu_a8.hpp"

namespace {
using namespace muse;

__device__ float block_peak(float x) {
    __shared__ float values[threads];
    unsigned t = threadIdx.x;
    values[t] = x;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d) values[t] = fmaxf(values[t], values[t + d]);
        __syncthreads();
    }
    return values[0];
}

enum SwiStage { WriteZ, ReadPeak, Both };
template <SwiStage stage>
__global__ void activate(const float *pairs, float *z, float *peaks) {
    unsigned i = blockIdx.x * threads + threadIdx.x;
    float value;
    if constexpr (stage == ReadPeak) value = z[i];
    else {
        value = swiglu(pairs[2 * i], pairs[2 * i + 1]);
        z[i] = value;
    }
    if constexpr (stage != WriteZ) {
        float peak = block_peak(fabsf(value));
        if (!threadIdx.x) peaks[blockIdx.x] = peak;
    }
}

// Stream ordering makes all 78 peaks visible. Each group computes the same sx.
__global__ void down_a8(const float *z, const float *peaks, float *sx, int8_t *codes, int32_t *sums) {
    unsigned t = threadIdx.x, i = blockIdx.x * threads + t;
    float scale = a8_scale(block_peak(t < tiles ? peaks[t] : 0.f));
    if (!i) *sx = scale;
    int code = a8_code(z[i], scale);
    codes[i] = code;
    __shared__ int partial[threads];
    partial[t] = code;
    __syncthreads();
    for (unsigned d = threads / 2; d; d /= 2) {
        if (t < d) partial[t] += partial[t + d];
        __syncthreads();
    }
    if (!t) sums[blockIdx.x] = partial[0];
}

void measure(const SwiCase &c, hipStream_t stream, std::ostream &log) {
    Buffer pairs, z, peaks, sx, codes, sums;
    upload(pairs, c.pairs, stream);
    z.allocate(ffn * sizeof(float));
    peaks.allocate(tiles * sizeof(float));
    sx.allocate(sizeof(float));
    codes.allocate(ffn);
    sums.allocate(tiles * sizeof(int32_t));
    auto launch = [&]<SwiStage stage>() {
        activate<stage><<<tiles, threads, 0, stream>>>(pairs.as<float>(), z.as<float>(), peaks.as<float>());
        HIP(hipGetLastError());
    };
    auto run = [&](bool fused) {
        if (fused) launch.template operator()<Both>();
        else {
            launch.template operator()<WriteZ>();
            launch.template operator()<ReadPeak>();
        }
        down_a8<<<tiles, threads, 0, stream>>>(z.as<float>(), peaks.as<float>(), sx.as<float>(),
                                               codes.as<int8_t>(), sums.as<int32_t>());
        HIP(hipGetLastError());
    };
    enum class Path { Split, Fused, Engine };
    auto check = [&](Path path) {
        Activation out(ffn);
        HIP(hipMemsetAsync(z.ptr, 0xff, ffn * sizeof(float), stream));
        HIP(hipMemsetAsync(peaks.ptr, 0xff, tiles * sizeof(float), stream));
        HIP(hipMemsetAsync(sx.ptr, 0xff, sizeof(float), stream));
        HIP(hipMemsetAsync(codes.ptr, 0x80, ffn, stream));
        HIP(hipMemsetAsync(sums.ptr, 0x80, tiles * sizeof(int32_t), stream));
        if (path == Path::Engine) {
            launch_swiglu_a8(stream, pairs.as<float>(), 1, ffn, z.as<float>(), peaks.as<float>(),
                              sx.as<float>(), codes.as<int8_t>(), sums.as<int32_t>());
            HIP(hipGetLastError());
        } else {
            run(path == Path::Fused);
        }
        std::array<float, tiles> maxima;
        HIP(hipMemcpyAsync(maxima.data(), peaks.ptr, sizeof(maxima), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(out.norm.data(), z.ptr, ffn * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(&out.scale, sx.ptr, sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(out.codes.data(), codes.ptr, ffn, hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(out.sums.data(), sums.ptr, tiles * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        for (unsigned g = 0; g < tiles; ++g) {
            float peak = 0;
            for (unsigned t = 0; t < threads; ++t)
                peak = std::max(peak, std::abs(out.norm[g * threads + t]));
            if (peak != maxima[g]) throw std::runtime_error("wrong local peak");
        }
        return out;
    };
    auto split = check(Path::Split);
    auto fused = check(Path::Fused);
    c.verify(split, fused, log);
    auto deployed = check(Path::Engine);
    deployed.compare(split);
    if (std::memcmp(deployed.norm.data(), split.norm.data(), ffn * sizeof(float)))
        throw std::runtime_error("engine SwiGLU differs from split path");
    Event start, stop;
    std::array<std::vector<double>, 2> times;
    for (int i = 0; i < 12; ++i) run(i % 2);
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
    log << ",\"backend\":\"hip\",\"warmup\":6,\"repeats\":60,\"z_bytes\":" << ffn * sizeof(float)
        << ",\"split_p50_us\":" << a.p50 << ",\"split_p95_us\":" << a.p95
        << ",\"fused_p50_us\":" << b.p50 << ",\"fused_p95_us\":" << b.p95;
}
} // namespace

int main() try {
    require_mi50();
    Stream stream;
    swi_cases([&](const SwiCase &c, std::ostream &log) { measure(c, stream.handle, log); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

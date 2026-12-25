#include "hip_bench.hpp"
#include "down_case.hpp"
#include "gemv.hpp"

using namespace muse;
namespace {
template <Mode mode>
__global__ void down_partial(const uint32_t *codes, const Params *params, const uint32_t *a,
                             const int32_t *sums, float sx, float *down, float *partial) {
    __shared__ float squares[4];
    float v = gemv_row<mode>(codes, params, a, sums, sx, 78);
    unsigned slot = threadIdx.x / 32;
    if (threadIdx.x % 32 == 0) {
        down[blockIdx.x * 4 + slot] = v;
        squares[slot] = v * v;
    }
    __syncthreads();
    if (!threadIdx.x)
        partial[blockIdx.x] = squares[0] + squares[1] + squares[2] + squares[3];
}

__global__ void separate_partial(const float *down, float *partial) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= partials) return;
    float sum = 0;
    for (unsigned i = 4 * j; i < 4 * j + 4; ++i) sum += down[i] * down[i];
    partial[j] = sum;
}

// One workgroup consumes all partials after the preceding launch completes.
__global__ void post_norm(const float *down, const float *partial, const float *weight,
                          const float *residual, float *mean, float *norm, float *out) {
    __shared__ float sums[post_threads];
    unsigned t = threadIdx.x;
    float sum = 0;
    for (unsigned i = t; i < partials; i += post_threads) sum += partial[i];
    sums[t] = sum;
    __syncthreads();
    for (unsigned d = post_threads / 2; d; d /= 2) {
        if (t < d) sums[t] += sums[t + d];
        __syncthreads();
    }
    float ms = sums[0] / hidden;
    if (!t) *mean = ms;
    float denom = sqrtf(ms + post_eps);
    for (unsigned i = t; i < hidden; i += post_threads) {
        float v = (down[i] / denom) * (1.f + weight[i]);
        norm[i] = v;
        out[i] = residual[i] + v;
    }
}

void measure(const DownCase &c, hipStream_t stream, std::ostream &log) {
    const auto &in = c.in;
    Buffer codes, params, a, sums, weight, residual, down, partial, mean, norm, out;
    upload(codes, in.codes, stream);
    upload(params, in.params, stream);
    upload(a, in.a, stream);
    upload(sums, in.sums, stream);
    upload(weight, c.weight, stream);
    upload(residual, c.residual, stream);
    for (auto *v : {&down, &norm, &out}) v->allocate(hidden * sizeof(float));
    partial.allocate(partials * sizeof(float));
    mean.allocate(sizeof(float));
    auto bench = [&]<Mode mode>() {
        auto run = [&](bool fused) {
            if (fused) {
                down_partial<mode><<<partials, 128, 0, stream>>>(codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), sums.as<int32_t>(), in.sx, down.as<float>(), partial.as<float>());
            } else {
                gemv<mode><<<partials, 128, 0, stream>>>(codes.as<uint32_t>(), params.as<Params>(),
                    a.as<uint32_t>(), sums.as<int32_t>(), in.sx, 78, down.as<float>());
                HIP(hipGetLastError());
                separate_partial<<<(partials + 255) / 256, 256, 0, stream>>>(down.as<float>(), partial.as<float>());
            }
            HIP(hipGetLastError());
            post_norm<<<1, post_threads, 0, stream>>>(down.as<float>(), partial.as<float>(), weight.as<float>(),
                residual.as<float>(), mean.as<float>(), norm.as<float>(), out.as<float>());
            HIP(hipGetLastError());
        };
        auto check = [&](bool fused) {
            std::vector<float> y(hidden);
            DownResult r;
            for (auto *v : {&down, &norm, &out}) HIP(hipMemsetAsync(v->ptr, 0xff, hidden * sizeof(float), stream));
            HIP(hipMemsetAsync(partial.ptr, 0xff, partials * sizeof(float), stream));
            HIP(hipMemsetAsync(mean.ptr, 0xff, sizeof(float), stream));
            run(fused);
            auto read = [&](auto &v, Buffer &b) {
                HIP(hipMemcpyAsync(v.data(), b.ptr, v.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            };
            read(y, down);
            read(r.partial, partial);
            read(r.norm, norm);
            read(r.output, out);
            HIP(hipMemcpyAsync(&r.mean_square, mean.ptr, sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP(hipStreamSynchronize(stream));
            return std::make_pair(std::move(y), std::move(r));
        };
        auto [base, split] = check(false);
        auto [y, fused] = check(true);
        auto same = [](const auto &x, const auto &y) {
            return !std::memcmp(x.data(), y.data(), x.size() * sizeof(float));
        };
        if (!same(base, y) || !same(split.norm, fused.norm) || !same(split.output, fused.output) ||
            !same(split.partial, fused.partial) || split.mean_square != fused.mean_square)
            throw std::runtime_error("fused down differs from split");
        c.report(mode, y, fused, log);
        Event start, stop;
        std::array<std::vector<double>, 2> times;
        for (unsigned i = 0; i < 12; ++i) run(i % 2);
        HIP(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < 60; ++i)
            for (unsigned j = 0; j < 2; ++j) {
                unsigned variant = (i + j) % 2;
                HIP(hipEventRecord(start.handle, stream));
                run(variant);
                HIP(hipEventRecord(stop.handle, stream));
                HIP(hipEventSynchronize(stop.handle));
                float ms;
                HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
                times[variant].push_back(ms * 1000.);
            }
        auto s = timing(times[0]), f = timing(times[1]);
        log << ",\"backend\":\"hip\",\"split_exact\":true,\"warmup\":6,\"repeats\":60"
            << ",\"split_p50_us\":" << s.p50 << ",\"split_p95_us\":" << s.p95
            << ",\"fused_p50_us\":" << f.p50 << ",\"fused_p95_us\":" << f.p95 << "}\n";
    };
    bench.template operator()<Meta>();
    bench.template operator()<Grouped>();
    bench.template operator()<Lut>();
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2) throw std::invalid_argument("expected down case");
    require_mi50();
    Stream stream;
    DownCase c(argv[1]);
    std::ostringstream report;
    measure(c, stream.handle, report);
    std::cout << report.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

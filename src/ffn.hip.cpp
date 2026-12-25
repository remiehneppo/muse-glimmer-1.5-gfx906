#include "ffn_case.hpp"
#include "gate_up_kernels.hpp"
#include "norm_kernels.hpp"
#include "swiglu_kernels.hpp"
#include "down_kernels.hpp"

namespace {
template <Mode mode>
__global__ void down_only(const uint32_t *codes, const Params *params, const uint32_t *a,
                          const int32_t *sums, const float *sx, float *out) {
    float v = gemv_row<mode>(codes, params, a, sums, *sx, tiles);
    if (threadIdx.x % 32 == 0) out[blockIdx.x * 4 + threadIdx.x / 32] = v;
}

struct DeviceA8 {
    Buffer values, sx, codes, sums;
    explicit DeviceA8(unsigned n) {
        values.allocate(n * sizeof(float));
        sx.allocate(sizeof(float));
        codes.allocate(n);
        sums.allocate(n / 256 * sizeof(int32_t));
    }
};

struct Pipeline {
    hipStream_t stream;
    DeviceA8 pre{hidden}, z{ffn};
    Buffer residual, before, after, gate_w, gate_p, down_w, down_p;
    Buffer pairs, peaks, down, partial, mean, norm, output;
    // Live temporary storage, excluding model, residual input and final output.
    static constexpr size_t intermediate =
        (hidden + ffn) * (sizeof(float) + 1) + (2 + hidden / 256 + tiles) * 4 +
        (2 * ffn + tiles + hidden + partials + 1 + hidden) * sizeof(float);

    Pipeline(const FfnCase &c, hipStream_t s) : stream(s) {
        upload(residual, c.pre.x, s);
        upload(before, c.pre.w, s);
        upload(after, c.down.weight, s);
        upload(gate_w, c.gate.codes, s);
        upload(gate_p, c.gate.params, s);
        upload(down_w, c.down.in.codes, s);
        upload(down_p, c.down.in.params, s);
        pairs.allocate(2 * ffn * sizeof(float));
        peaks.allocate(tiles * sizeof(float));
        partial.allocate(partials * sizeof(float));
        mean.allocate(sizeof(float));
        for (auto *v : {&down, &norm, &output}) v->allocate(hidden * sizeof(float));
    }

    template <Mode mode> unsigned run(bool fused) {
        unsigned launches = 0;
        auto launched = [&] { HIP(hipGetLastError()); ++launches; };
        auto start = [&]<Stage stage>() {
            process<stage><<<1, threads, 0, stream>>>(residual.as<float>(), before.as<float>(), hidden,
                1e-5f, true, pre.values.as<float>(), pre.sx.as<float>(), pre.codes.as<int8_t>(), pre.sums.as<int32_t>());
            launched();
        };
        auto gate = [&]<unsigned B>(unsigned first) {
            project_pair<mode, B><<<ffn / 4, 128, 0, stream>>>(gate_w.as<uint32_t>(), gate_p.as<Params>(),
                pre.codes.as<uint32_t>(), pre.sums.as<int32_t>(), pre.sx.as<float>(), hidden / 256,
                ffn, first, pairs.as<float>());
            launched();
        };
        auto act = [&]<SwiStage stage>() {
            activate<stage><<<tiles, threads, 0, stream>>>(pairs.as<float>(), z.values.as<float>(), peaks.as<float>());
            launched();
        };
        if (fused) {
            start.template operator()<Fused>();
            gate.template operator()<2>(0);
            act.template operator()<Both>();
        } else {
            start.template operator()<Norm>();
            start.template operator()<Quant>();
            gate.template operator()<1>(0);
            gate.template operator()<1>(1);
            act.template operator()<WriteZ>();
            act.template operator()<ReadPeak>();
        }
        down_a8<<<tiles, threads, 0, stream>>>(z.values.as<float>(), peaks.as<float>(), z.sx.as<float>(),
            z.codes.as<int8_t>(), z.sums.as<int32_t>());
        launched();
        if (fused) {
            down_partial<mode><<<partials, 128, 0, stream>>>(down_w.as<uint32_t>(), down_p.as<Params>(),
                z.codes.as<uint32_t>(), z.sums.as<int32_t>(), z.sx.as<float>(), down.as<float>(), partial.as<float>());
            launched();
        } else {
            down_only<mode><<<partials, 128, 0, stream>>>(down_w.as<uint32_t>(), down_p.as<Params>(),
                z.codes.as<uint32_t>(), z.sums.as<int32_t>(), z.sx.as<float>(), down.as<float>());
            launched();
            separate_partial<<<(partials + 255) / 256, 256, 0, stream>>>(down.as<float>(), partial.as<float>());
            launched();
        }
        post_norm<<<1, post_threads, 0, stream>>>(down.as<float>(), partial.as<float>(), after.as<float>(),
            residual.as<float>(), mean.as<float>(), norm.as<float>(), output.as<float>());
        launched();
        return launches;
    }

    template <Mode mode> FfnResult check(bool fused, unsigned &launches) {
        FfnResult r;
        auto transfer = [&](bool clear) {
            auto copy = [&](Buffer &src, auto *dst, size_t n) {
                if (clear) HIP(hipMemsetAsync(src.ptr, 0xff, n * sizeof(*dst), stream));
                else HIP(hipMemcpyAsync(dst, src.ptr, n * sizeof(*dst), hipMemcpyDeviceToHost, stream));
            };
            auto read = [&](Buffer &src, auto &v) { copy(src, v.data(), v.size()); };
            auto activation = [&](DeviceA8 &src, Activation &dst) {
                read(src.values, dst.norm);
                copy(src.sx, &dst.scale, 1);
                read(src.codes, dst.codes);
                read(src.sums, dst.sums);
            };
            activation(pre, r.pre);
            activation(z, r.z);
            read(pairs, r.pairs);
            read(down, r.down);
            read(partial, r.post.partial);
            read(norm, r.post.norm);
            read(output, r.post.output);
            copy(mean, &r.post.mean_square, 1);
        };
        transfer(true);
        HIP(hipMemsetAsync(peaks.ptr, 0xff, tiles * sizeof(float), stream));
        launches = run<mode>(fused);
        transfer(false);
        HIP(hipStreamSynchronize(stream));
        return r;
    }

    template <Mode mode> FfnResult measure(FfnCase &c, std::ostream &log) {
        unsigned separate, combined;
        auto split = check<mode>(false, separate);
        auto result = check<mode>(true, combined);
        compare_ffn(split, result);
        // Validate both projections against the actual device A8, even when
        // rounding at an earlier stage changed a code relative to Meta.
        auto verify = [](GemvInput &in, const Activation &x, const auto &out) {
            in.a = x.codes;
            in.sums = x.sums;
            in.sx = x.scale;
            if (!same_bits(in.emulate(mode == Lut ? Meta : mode), out))
                throw std::runtime_error("FFN projection mismatch");
        };
        c.report(mode, result, log);
        verify(c.gate, result.pre, result.pairs);
        verify(c.down.in, result.z, result.down);
        std::vector<float> reference_z(ffn);
        for (unsigned i = 0; i < ffn; ++i)
            reference_z[i] = swiglu(result.pairs[2*i], result.pairs[2*i+1]);
        if (error(result.pre.norm, c.pre.ref.norm).rel_l2 >= 1e-5 ||
            error(result.z.norm, reference_z).rel_l2 >= 1e-5)
            throw std::runtime_error("FFN activation mismatch");
        auto post = down_cpu(result.down, c.down.weight, c.pre.x);
        if (post.partial != result.post.partial || post.mean_square != result.post.mean_square ||
            error(post.norm, result.post.norm).rel_l2 >= 1e-5 ||
            error(post.output, result.post.output).rel_l2 >= 1e-5)
            throw std::runtime_error("FFN residual mismatch");
        Event start, stop;
        std::array<std::vector<double>, 2> times;
        for (int i = 0; i < 12; ++i) run<mode>(i % 2);
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < 60; ++i)
            for (int j = 0; j < 2; ++j) {
                int index = (i + j) % 2;
                HIP(hipEventRecord(start.handle, stream));
                run<mode>(index);
                HIP(hipEventRecord(stop.handle, stream));
                HIP(hipEventSynchronize(stop.handle));
                float ms;
                HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
                times[index].push_back(ms * 1000.);
            }
        auto s = timing(times[0]), f = timing(times[1]);
        log << ",\"backend\":\"hip\",\"split_exact\":true,\"warmup\":6,\"repeats\":60"
            << ",\"split_launches\":" << separate << ",\"fused_launches\":" << combined
            << ",\"intermediate_bytes\":" << intermediate
            << ",\"split_p50_us\":" << s.p50 << ",\"split_p95_us\":" << s.p95
            << ",\"fused_p50_us\":" << f.p50 << ",\"fused_p95_us\":" << f.p95 << "}\n";
        return result;
    }
};
} // namespace

int main(int argc, char **argv) try {
    if (argc != 3) throw std::invalid_argument("expected gate/up and down cases");
    require_mi50();
    FfnCase c(argv[1], argv[2]);
    Stream stream;
    Pipeline pipeline(c, stream.handle);
    std::ostringstream log;
    auto meta = pipeline.measure<Meta>(c, log);
    pipeline.measure<Grouped>(c, log);
    auto lut = pipeline.measure<Lut>(c, log);
    compare_ffn(meta, lut);
    std::cout << log.str();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

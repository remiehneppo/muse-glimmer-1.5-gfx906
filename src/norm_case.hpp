#pragma once
#include "a8.hpp"
#include "bench_stats.hpp"
#include <array>
#include <iostream>
#include <sstream>

namespace muse {
constexpr unsigned threads = 256;

struct Activation {
    std::vector<float> norm;
    std::vector<int8_t> codes;
    std::vector<int32_t> sums;
    float scale = 0;
    explicit Activation(unsigned k) : norm(k), codes(k), sums(k / 256) {}

    void quantize() {
        float peak = 0;
        for (auto x : norm) {
            if (!std::isfinite(x))
                throw std::runtime_error("non-finite norm");
            peak = std::max(peak, std::abs(x));
        }
        scale = a8_scale(peak);
        if (!std::isfinite(scale))
            throw std::runtime_error("scale overflow");
        std::fill(sums.begin(), sums.end(), 0);
        for (unsigned i = 0; i < norm.size(); ++i) {
            codes[i] = a8_code(norm[i], scale);
            sums[i / 256] += codes[i];
        }
    }
    void compare(const Activation &ref) const {
        if (scale != ref.scale || codes != ref.codes || sums != ref.sums)
            throw std::runtime_error("A8 scale, codes or sums differ");
    }
};

struct NormCase {
    unsigned k, centered, measure;
    float eps;
    std::vector<float> x, w;
    Activation ref;
    explicit NormCase(unsigned width) : k(width), x(k), w(k), ref(k) {
        auto read = [](auto *p, unsigned n) {
            if (!std::cin.read(reinterpret_cast<char *>(p), n * sizeof(*p)))
                throw std::runtime_error("truncated norm case");
        };
        read(&centered, 1);
        read(&measure, 1);
        read(&eps, 1);
        if (centered > 1 || measure > 1 || !(eps == 1e-5f || eps == 1e-8f))
            throw std::runtime_error("invalid norm parameters");
        read(x.data(), k);
        read(w.data(), k);
        for (unsigned i = 0; i < k; ++i)
            if (!std::isfinite(x[i]) || !std::isfinite(w[i]))
                throw std::runtime_error("invalid norm input");
        read(ref.norm.data(), k);
        read(&ref.scale, 1);
        read(ref.codes.data(), k);
        read(ref.sums.data(), k / 256);
        Activation check(k);
        check.norm = ref.norm;
        check.quantize();
        check.compare(ref);
    }

    Activation emulate() const {
        std::array<float, threads> partial{};
        for (unsigned i = 0; i < k; ++i)
            partial[i % threads] += x[i] * x[i];
        for (unsigned d = threads / 2; d; d /= 2)
            for (unsigned lane = 0; lane < d; ++lane)
                partial[lane] += partial[lane + d];
        float denom = std::sqrt(partial[0] / k + eps);
        Activation out(k);
        for (unsigned i = 0; i < k; ++i)
            out.norm[i] = (x[i] / denom) * (centered ? 1.f + w[i] : w[i]);
        out.quantize();
        return out;
    }

    void report(const Activation &out, std::ostream &log) const {
        auto e = error(out.norm, ref.norm);
        if (e.rel_l2 >= 1e-5)
            throw std::runtime_error("norm error exceeds tolerance");
        Activation same(k);
        same.norm = out.norm;
        same.quantize();
        out.compare(same);
        unsigned changed = 0;
        for (unsigned i = 0; i < k; ++i)
            changed += out.codes[i] != ref.codes[i];
        log << "{\"k\":" << k << ",\"rel_l2\":" << e.rel_l2 << ",\"max_abs\":" << e.max_abs
            << ",\"scale_changed\":" << (out.scale != ref.scale) << ",\"codes_changed\":" << changed
            << ",\"sums_changed\":" << (out.sums != ref.sums);
    }
};

template <class Run> void cases(Run run) {
    std::ostringstream log;
    unsigned count = 0;
    while (std::cin.peek() != EOF) {
        unsigned k;
        if (!std::cin.read(reinterpret_cast<char *>(&k), sizeof(k)) ||
            !(k == 4096 || k == 6656 || k == 19968))
            throw std::runtime_error("invalid K");
        run(NormCase(k), log);
        log << "}\n";
        ++count;
    }
    if (!count)
        throw std::runtime_error("empty input");
    std::cout << log.str();
}
} // namespace muse

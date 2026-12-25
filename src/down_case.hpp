#pragma once
#include "bench_input.hpp"
#include "down.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>

namespace muse {
struct DownCase {
    GemvInput in;
    std::vector<float> weight, residual, norm, expected, meta;
    DownResult ref;

    explicit DownCase(const char *path) : in(path), weight(hidden), residual(hidden), norm(hidden), expected(hidden) {
        if (in.n != hidden || in.k != 19968) throw std::invalid_argument("expected down projection");
        for (auto *v : {&weight, &residual, &norm, &expected})
            if (!std::cin.read(reinterpret_cast<char *>(v->data()), hidden * sizeof(float)))
                throw std::invalid_argument("truncated post-norm case");
        if (std::cin.peek() != EOF) throw std::invalid_argument("trailing post-norm data");
        ref = down_cpu(in.meta, weight, residual);
        if (error(ref.norm, norm).rel_l2 >= 1e-5 || error(ref.output, expected).rel_l2 >= 1e-5)
            throw std::runtime_error("residual trace mismatch");
        meta = in.emulate(Meta);
    }

    void report(Mode mode, const std::vector<float> &down, const DownResult &r, std::ostream &log) const {
        const auto &own = mode == Grouped ? in.grouped : in.meta;
        if (error(down, own).rel_l2 >= 1e-5 ||
            (mode != Grouped && std::memcmp(down.data(), meta.data(), hidden * sizeof(float))))
            throw std::runtime_error("down projection mismatch");
        auto check = down_cpu(down, weight, residual);
        if (r.partial != check.partial || r.mean_square != check.mean_square ||
            error(r.norm, check.norm).rel_l2 >= 1e-5 || error(r.output, check.output).rel_l2 >= 1e-5)
            throw std::runtime_error("post-norm mismatch");
        for (unsigned i = 0; i < hidden; ++i)
            if (r.output[i] != residual[i] + r.norm[i])
                throw std::runtime_error("residual addition mismatch");
        log << std::setprecision(17) << "{\"mode\":" << json_string(names[mode])
            << ",\"revision\":" << json_string(MUSE_REVISION)
            << ",\"mean_square\":" << r.mean_square;
        auto metric = [&](const char *name, const auto &a, const auto &b) {
            auto e = error(a, b);
            if (mode != Grouped && e.rel_l2 >= 1e-5) throw std::runtime_error("Meta trace mismatch");
            log << ",\"" << name << "_rel_l2\":" << e.rel_l2 << ",\"" << name << "_max_abs\":" << e.max_abs;
        };
        metric("down", down, in.meta);
        metric("norm", r.norm, norm);
        metric("output", r.output, expected);
    }
};
} // namespace muse

#pragma once
#include "down_case.hpp"
#include "gate_up.hpp"
#include "swiglu.hpp"

namespace muse {
struct FfnResult {
    Activation pre{hidden}, z{ffn};
    std::vector<float> pairs, down;
    DownResult post;
    FfnResult() : pairs(2 * ffn), down(hidden) {}
};

inline NormCase read_pre() {
    unsigned k;
    if (!std::cin.read(reinterpret_cast<char *>(&k), sizeof(k)) || k != hidden)
        throw std::invalid_argument("invalid FFN width");
    NormCase pre(k);
    if (!pre.centered || pre.eps != 1e-5f) throw std::invalid_argument("invalid FFN pre-norm");
    return pre;
}

inline bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

inline void compare_ffn(const FfnResult &a, const FfnResult &b) {
    a.pre.compare(b.pre);
    a.z.compare(b.z);
    if (!same_bits(a.pre.norm, b.pre.norm) || !same_bits(a.pairs, b.pairs) ||
        !same_bits(a.z.norm, b.z.norm) || !same_bits(a.down, b.down) ||
        !same_bits(a.post.partial, b.post.partial) || a.post.mean_square != b.post.mean_square ||
        !same_bits(a.post.norm, b.post.norm) || !same_bits(a.post.output, b.post.output))
        throw std::runtime_error("FFN stages differ");
}

struct FfnCase {
    NormCase pre;
    SwiCase swi;
    GemvInput gate;
    DownCase down;

    FfnCase(const char *pairs, const char *projection)
        : pre(read_pre()), gate(pairs), down(projection) {
        require_gate_up(gate);
        auto match = [](const Activation &x, const GemvInput &in) {
            return x.codes == in.a && x.scale == in.sx && x.sums == in.sums;
        };
        if (!match(pre.ref, gate) || !match(swi.ref, down.in) ||
            !same_bits(swi.pairs, gate.meta) || !same_bits(pre.x, down.residual))
            throw std::runtime_error("inconsistent FFN fixtures");
    }

    template <Mode mode> FfnResult emulate() {
        FfnResult r;
        r.pre = pre.emulate();
        gate_up_cpu<mode>(gate.codes.data(), gate.params.data(), r.pre.codes.data(), r.pre.sums.data(),
                          r.pre.scale, hidden / 256, ffn, r.pairs.data());
        for (unsigned i = 0; i < ffn; ++i)
            r.z.norm[i] = swiglu(r.pairs[2*i], r.pairs[2*i+1]);
        r.z.quantize();
        auto &in = down.in;
        in.a = r.z.codes;
        in.sx = r.z.scale;
        in.sums = r.z.sums;
        r.down = in.emulate(mode);
        r.post = down_cpu(r.down, down.weight, pre.x);
        return r;
    }

    void report(Mode mode, const FfnResult &r, std::ostream &log) const {
        log << std::setprecision(17) << "{\"revision\":" << json_string(MUSE_REVISION)
            << ",\"mode\":" << json_string(names[mode]);
        auto quant = [&](const char *name, const Activation &x, const Activation &ref) {
            auto check = x;
            check.quantize();
            check.compare(x);
            unsigned diff = 0;
            for (unsigned i = 0; i < x.codes.size(); ++i) diff += x.codes[i] != ref.codes[i];
            log << ",\"" << name << "_codes_changed\":" << diff
                << ",\"" << name << "_scale_changed\":" << (x.scale != ref.scale);
        };
        quant("pre", r.pre, pre.ref);
        quant("down", r.z, swi.ref);
        auto metric = [&](const char *key, const auto &v, const auto &ref) {
            auto e = error(v, ref);
            log << ",\"" << key << "_rel_l2\":" << e.rel_l2 << ",\"" << key << "_max_abs\":" << e.max_abs;
        };
        metric("pre", r.pre.norm, pre.ref.norm);
        metric("pairs", r.pairs, gate.meta);
        metric("z", r.z.norm, swi.ref.norm);
        metric("down", r.down, down.in.meta);
        metric("norm", r.post.norm, down.norm);
        metric("output", r.post.output, down.expected);
        if (mode == Grouped) {
            // Keep grouped down arithmetic but restore Meta's A8 to isolate upstream drift.
            auto control = down_cpu(down.in.grouped, down.weight, pre.x);
            metric("output_meta_a8", control.output, down.expected);
            metric("output_vs_control", r.post.output, control.output);
        }
    }
};
} // namespace muse

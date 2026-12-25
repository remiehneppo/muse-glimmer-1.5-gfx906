#pragma once
#include "norm_case.hpp"
#include <cstring>
#include <iomanip>

namespace muse {
constexpr unsigned ffn = 19968, tiles = ffn / 256;
static_assert(tiles == 78 && threads == 256);

#ifdef __HIP__
__host__ __device__
#endif
inline float swiglu(float gate, float up) {
    float sigmoid = expf(-(fmaxf(0.f, -gate) + log1pf(expf(-fabsf(gate)))));
    return (gate * sigmoid) * up;
}

struct SwiCase {
    std::vector<float> pairs;
    Activation ref;
    SwiCase() : pairs(ffn * 2), ref(ffn) {
        for (auto *v : {&pairs, &ref.norm}) {
            if (!std::cin.read(reinterpret_cast<char *>(v->data()), v->size() * sizeof(float)))
                throw std::runtime_error("truncated SwiGLU case");
            for (float x : *v)
                if (!std::isfinite(x)) throw std::runtime_error("non-finite SwiGLU case");
        }
        ref.quantize();
        Activation oracle(ffn);
        if (!std::cin.read(reinterpret_cast<char *>(&oracle.scale), sizeof(float)) ||
            !std::cin.read(reinterpret_cast<char *>(oracle.codes.data()), ffn) ||
            !std::cin.read(reinterpret_cast<char *>(oracle.sums.data()), tiles * sizeof(int32_t)))
            throw std::runtime_error("truncated NumPy A8 reference");
        ref.compare(oracle);
    }

    Activation emulate(bool fused) const {
        Activation out(ffn);
        std::array<float, tiles> peaks{};
        for (unsigned i = 0; i < ffn; ++i) {
            float z = swiglu(pairs[2 * i], pairs[2 * i + 1]);
            if (!std::isfinite(z)) throw std::runtime_error("SwiGLU overflow");
            out.norm[i] = z;
            if (fused) peaks[i / 256] = std::max(peaks[i / 256], std::abs(z));
        }
        if (!fused) {
            out.quantize();
            return out;
        }
        out.scale = a8_scale(*std::max_element(peaks.begin(), peaks.end()));
        if (!std::isfinite(out.scale)) throw std::runtime_error("SwiGLU scale overflow");
        for (unsigned i = 0; i < ffn; ++i) {
            out.codes[i] = a8_code(out.norm[i], out.scale);
            out.sums[i / 256] += out.codes[i];
        }
        return out;
    }

    void verify(const Activation &split, const Activation &fused, std::ostream &log) const {
        if (std::memcmp(split.norm.data(), fused.norm.data(), ffn * sizeof(float)))
            throw std::runtime_error("SwiGLU z differs between paths");
        fused.compare(split);
        auto e = error(fused.norm, ref.norm);
        if (e.rel_l2 >= 1e-5) throw std::runtime_error("SwiGLU exceeds tolerance");
        auto recoded = fused;
        recoded.quantize();
        fused.compare(recoded);
        unsigned codes = 0, sums = 0;
        for (unsigned i = 0; i < ffn; ++i) codes += fused.codes[i] != ref.codes[i];
        for (unsigned g = 0; g < tiles; ++g) sums += fused.sums[g] != ref.sums[g];
        log << std::setprecision(17) << "{\"k\":" << ffn << ",\"tiles\":" << tiles
            << ",\"split_exact\":true,\"rel_l2\":" << e.rel_l2 << ",\"max_abs\":" << e.max_abs
            << ",\"sx\":" << fused.scale << ",\"scale_changed\":" << (fused.scale != ref.scale)
            << ",\"codes_changed\":" << codes << ",\"sums_changed\":" << sums;
    }
};

template <class Run> void swi_cases(Run run) {
    std::ostringstream log;
    while (std::cin.peek() != EOF) {
        run(SwiCase(), log);
        log << "}\n";
    }
    if (!log.tellp()) throw std::runtime_error("empty SwiGLU input");
    std::cout << log.str();
}
} // namespace muse

#pragma once
#include "bench_input.hpp"
#include "pipeline.hpp"
#include <iomanip>
#include <ostream>

namespace muse {
template <unsigned Groups, unsigned U, unsigned P>
void check_pipeline(const GemvInput &in, std::ostream &report) {
    struct Tile {
        std::array<uint32_t, 32> words;
        unsigned group;
        Params params;
        int32_t sum;
    };
    std::vector<float> out(in.n);
    std::vector<uint32_t> a(in.k / 4);
    std::memcpy(a.data(), in.a.data(), in.k);
    for (unsigned row = 0; row < in.n; ++row) {
        float total = 0;
        auto load = [&](unsigned g) {
            unsigned j = row * Groups + g;
            Tile tile{{}, g, in.params[j], in.sums[g]};
            std::copy_n(in.codes.data() + j * 32, 32, tile.words.data());
            return tile;
        };
        auto consume = [&](unsigned g, const Tile &tile) {
            if (tile.group != g)
                throw std::runtime_error("incorrect pipeline order");
            int32_t dot = 0;
            for (unsigned l = 0; l < 32; ++l) {
                unsigned i = 64 * g + l * 2;
                dot += lane_dot(tile.words[l], a[i], a[i + 1]);
            }
            total += (dot + tile.sum * float(tile.params.offset)) * float(tile.params.scale);
        };
        pipeline<Groups, U, P>(load, consume);
        out[row] = total * in.sx;
    }
    auto own = error(out, in.grouped), meta = error(out, in.meta);
    if (own.max_abs != 0)
        throw std::runtime_error("pipeline changed grouped output");
    report << std::setprecision(17) << "{\"backend\":\"cpu\",\"revision\":" << json_string(MUSE_REVISION)
           << ",\"seed\":" << in.seed << ",\"n\":" << in.n << ",\"k\":" << in.k
           << ",\"unroll\":" << U << ",\"prefetch\":" << P << ",\"max_abs\":" << own.max_abs
           << ",\"meta_rel_l2\":" << meta.rel_l2 << ",\"meta_max_abs\":" << meta.max_abs << "}\n";
}

template <unsigned Groups>
void check_pipelines(const GemvInput &in, std::ostream &report) {
    auto check = [&]<unsigned U>() {
        check_pipeline<Groups, U, 0>(in, report);
        check_pipeline<Groups, U, 1>(in, report);
        check_pipeline<Groups, U, 2>(in, report);
    };
    check.template operator()<1>();
    check.template operator()<2>();
    check.template operator()<4>();
}
} // namespace muse

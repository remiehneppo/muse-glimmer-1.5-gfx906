#pragma once
#include "catalog.hpp"

namespace muse {
struct Config {
    Kernel kernel;
    unsigned threads = 128;
    unsigned unroll = 1;
    unsigned prefetch = 0;
};

constexpr std::string_view reject_config(const Config &c, const Request &r,
                                         unsigned wave, unsigned lds, unsigned max_threads) {
    if (wave != 64) return "wavefront";
    if (lds > 65536) return "LDS";
    if (!compatible(c.kernel, r)) return "layout, shape or alignment";
    if (c.threads > max_threads || (c.threads != 64 && c.threads != 128 && c.threads != 256))
        return "workgroup";
    if (!c.kernel.tiled && c.threads != 128) return "fixed workgroup";
    if (r.n % (c.threads / c.kernel.lanes) || (c.kernel.lanes == 64 && r.k % 512))
        return "partial tile";
    if ((c.unroll != 1 && c.unroll != 2 && c.unroll != 4) || c.prefetch > 2)
        return "unsupported pipeline";
    if ((c.unroll != 1 || c.prefetch != 0) && (c.kernel != tile32 || c.threads != 128))
        return "not compiled";
    return {};
}

// Different block sizes share a tiled specialization. Keep Meta first.
constexpr auto tuning_space() {
    std::array<Config, 24> configs{};
    unsigned i = 0;
    for (auto kernel : catalog) {
        configs[i++] = {kernel};
        if (kernel.tiled) {
            configs[i++] = {kernel, 64};
            configs[i++] = {kernel, 256};
        }
    }
    // Isolate the K-loop parameters on one layout to bound code size.
    for (unsigned u : {1u, 2u, 4u})
        for (unsigned p : {0u, 1u, 2u})
            if (u != 1 || p != 0)
                configs[i++] = {tile32, 128, u, p};
    if (i != configs.size()) throw "invalid tuning budget";
    return configs;
}
constexpr auto tuning = tuning_space();
} // namespace muse

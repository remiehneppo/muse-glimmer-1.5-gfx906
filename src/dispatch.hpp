#pragma once
#include "tuning.hpp"
#include <string>
#include <stdexcept>

namespace muse {
inline std::string candidate_id(const Config &c) {
    std::string id(c.kernel.id);
    if (c.unroll != 1 || c.prefetch)
        return id + "@128-u" + std::to_string(c.unroll) + "-p" + std::to_string(c.prefetch);
    if (c.threads != 128)
        return id + "@" + std::to_string(c.threads);
    return id;
}

// Invalid selections may only fall back to a compatible Meta kernel.
inline size_t dispatch_index(std::string_view id, const Request &request) {
    if (!compatible(meta_kernel, request))
        throw std::invalid_argument("no compatible Meta kernel");
    for (size_t i = 1; i < tuning.size(); ++i)
        if (candidate_id(tuning[i]) == id && compatible(tuning[i].kernel, request))
            return i;
    return 0;
}
} // namespace muse

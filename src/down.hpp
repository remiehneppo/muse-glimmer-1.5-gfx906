#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace muse {
constexpr unsigned hidden = 6656, partials = hidden / 4, post_threads = 256;
constexpr float post_eps = 1e-8f;
struct DownResult {
    std::vector<float> norm, output, partial;
    float mean_square = 0;
    DownResult() : norm(hidden), output(hidden), partial(partials) {}
};

inline DownResult down_cpu(const std::vector<float> &down, const std::vector<float> &weight,
                           const std::vector<float> &residual) {
    for (auto *v : {&down, &weight, &residual})
        if (v->size() != hidden || !std::all_of(v->begin(), v->end(), [](float x){return std::isfinite(x);}))
            throw std::invalid_argument("invalid post-norm vector");
    DownResult r;
    std::array<float, post_threads> sums{};
    for (unsigned j = 0; j < partials; ++j) {
        for (unsigned i = 4 * j; i < 4 * j + 4; ++i)
            r.partial[j] += down[i] * down[i];
        sums[j % post_threads] += r.partial[j];
    }
    for (unsigned d = post_threads / 2; d; d /= 2)
        for (unsigned t = 0; t < d; ++t)
            sums[t] += sums[t + d];
    r.mean_square = sums[0] / hidden;
    if (!std::isfinite(r.mean_square)) throw std::invalid_argument("square overflow");
    float denom = std::sqrt(r.mean_square + post_eps);
    for (unsigned i = 0; i < hidden; ++i) {
        r.norm[i] = (down[i] / denom) * (1.f + weight[i]);
        r.output[i] = residual[i] + r.norm[i];
        if (!std::isfinite(r.output[i])) throw std::invalid_argument("post-norm overflow");
    }
    return r;
}
} // namespace muse

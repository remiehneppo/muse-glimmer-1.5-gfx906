#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace muse {
constexpr int window = 2048, max_context = 1 << 20, vocab = 202048;
constexpr int eos = 200001, eot = 200008;

struct Plan {
    const int capacity, chunk, ring;

    static int ring_slots(int c, int u) {
        if (c < 1 || c > max_context || u < 1 || u > std::min(c, 1024))
            throw std::invalid_argument("invalid capacity or chunk");
        return std::min(c, window + u);
    }

    Plan(int c, int u) : capacity(c), chunk(u), ring(ring_slots(c, u)) {}

    void validate(int pos, std::span<const int> ids, int reserve = 0) const;
};

inline void Plan::validate(int pos, std::span<const int> ids, int reserve) const {
    if (pos < 0 || pos > capacity || reserve < 0 || reserve > capacity - pos || ids.empty() ||
        ids.size() > size_t(capacity - pos - reserve))
        throw std::invalid_argument("empty input or context overflow");
    for (int id : ids)
        if (id < 0 || id >= vocab)
            throw std::invalid_argument("invalid token ID");
}

inline bool extends(std::span<const int> prompt, std::span<const int> history) {
    return prompt.size() >= history.size() &&
           std::equal(history.begin(), history.end(), prompt.begin());
}
} // namespace muse

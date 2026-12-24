#pragma once
#include "plan.hpp"
#include <vector>

namespace muse {
inline bool extends(std::span<const int> prompt, std::span<const int> history) {
    return prompt.size() >= history.size() &&
           std::equal(history.begin(), history.end(), prompt.begin());
}

template <class Forward>
std::vector<int> generate(const Plan &plan, std::span<const int> prompt, int limit, Forward forward) {
    if (limit < 1)
        throw std::invalid_argument("expected a positive generation limit");
    plan.validate(0, prompt, limit);
    std::vector<int> result;
    result.reserve(limit);
    int token = forward(prompt);
    for (;;) {
        result.push_back(token);
        if (token == eos || token == eot || int(result.size()) == limit)
            return result;
        token = forward(std::span<const int>(&token, 1));
    }
}
} // namespace muse

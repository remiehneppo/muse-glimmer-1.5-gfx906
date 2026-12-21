#pragma once
#include "model.hpp"
#include <iosfwd>
#include <vector>

namespace muse {
struct Timing {
    float to_logits_ms, total_ms;
};

inline bool extends(std::span<const int> prompt, std::span<const int> history) {
    return prompt.size() >= history.size() &&
           std::equal(history.begin(), history.end(), prompt.begin());
}

class Engine {
    struct State;
    std::unique_ptr<State> state;

  public:
    Engine(const char *path, Plan plan);
    ~Engine();
    // The prompt contains the entire rendered history for this session.
    int prefill(std::span<const int> prompt);
    int forward(std::span<const int> ids, std::span<float> logits = {}, Timing *timing = nullptr,
                std::ostream *trace = nullptr);
    void reset();
    int position() const;
    Plan plan() const;
};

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

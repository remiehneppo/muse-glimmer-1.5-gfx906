#pragma once
#include "generation.hpp"
#include <cmath>
#include <optional>
#include <string>

namespace muse {
struct AdapterKey {
    std::string revision, sha256, implementation;
    float effective_scale;
    bool operator==(const AdapterKey &) const = default;
};

struct PrefixKey {
    std::string model_revision, tokenizer_hash, kv_layout, arithmetic;
    std::optional<AdapterKey> adapter;
    bool operator==(const PrefixKey &) const = default;

    void validate() const {
        if (model_revision.empty() || tokenizer_hash.empty() || kv_layout.empty() || arithmetic.empty())
            throw std::invalid_argument("incomplete prefix identity");
        // Disabled adapters have no key. Never alias an unknown adapter to the base.
        if (adapter && (adapter->revision.empty() || adapter->sha256.empty() ||
                        adapter->implementation.empty() || !std::isfinite(adapter->effective_scale) ||
                        adapter->effective_scale == 0))
            throw std::invalid_argument("invalid active adapter");
    }
};

// Metadata for one session. The owner holds the actual KV and last logits.
// Position zero always implies a cold start, including after a failed forward.
class PrefixState {
    Plan plan;
    std::optional<PrefixKey> key;
    std::vector<int> history;
    bool logits = false;

public:
    explicit PrefixState(Plan p) : plan(p) {}
    int position() const { return static_cast<int>(history.size()); }
    bool has_logits() const { return logits; }
    void discard_logits() { logits = false; }
    void reset() {
        key.reset();
        history.clear();
        logits = false;
    }
    void rollback(size_t new_len) {
        if (new_len > history.size())
            throw std::invalid_argument("prefix rollback exceeds history size");
        history.resize(new_len);
        logits = false;
    }

    // Return the number of reusable tokens. Only a complete prefix can be
    // extended: a shorter common prefix may have already fallen out of SWA.
    int prepare(const PrefixKey &requested, std::span<const int> prompt, int reserve = 0) {
        requested.validate();
        plan.validate(0, prompt, reserve);
        if (key != requested || !extends(prompt, history) ||
            (history.size() == prompt.size() && !logits)) {
            reset();
            key = requested;
        }
        return position();
    }

    // Append only after all layers have written KV successfully. A sampled
    // token does not enter history until it is subsequently forwarded.
    template <class Write>
    void forward(std::span<const int> ids, Write write) {
        if (!key) throw std::logic_error("prepare a prefix first");
        plan.validate(position(), ids);
        if (ids.size() > static_cast<size_t>(plan.chunk))
            throw std::invalid_argument("prefix write exceeds chunk size");
        try {
            logits = write(position(), ids);
            history.insert(history.end(), ids.begin(), ids.end());
        } catch (...) {
            reset();
            throw;
        }
    }
};
} // namespace muse

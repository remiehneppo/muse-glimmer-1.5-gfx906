#pragma once
#include "plan.hpp"
#include <vector>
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
        if (adapter &&
            (adapter->revision.empty() || adapter->sha256.empty() || adapter->implementation.empty() ||
             !std::isfinite(adapter->effective_scale) || adapter->effective_scale == 0))
            throw std::invalid_argument("invalid active adapter");
    }
};

// Metadata for one session. The owner holds the actual KV and last logits.
// Position zero always implies a cold start, including after a failed forward.
class PrefixState {
    Plan plan;
    std::optional<PrefixKey> key;
    std::vector<int> history, chunks;
    size_t ring_watermark_ = 0;
    size_t prev_ring_watermark_ = 0;
    bool logits = false;

  public:
    explicit PrefixState(Plan p) : plan(p) {}
    const std::vector<int> &ids() const { return history; }
    const std::vector<int> &schedule() const { return chunks; }
    void restore(const PrefixState &saved) {
        if (plan.capacity != saved.plan.capacity || plan.chunk != saved.plan.chunk)
            throw std::invalid_argument("incompatible snapshot");
        history = saved.history;
        chunks = saved.chunks;
        prev_ring_watermark_ = ring_watermark_;
        ring_watermark_ = history.size();
        key = saved.key;
        logits = saved.logits;
    }
    int position() const { return static_cast<int>(history.size()); }
    bool has_logits() const { return logits; }
    void discard_logits() { logits = false; }
    void reset() {
        key.reset();
        history.clear();
        chunks.clear();
        ring_watermark_ = 0;
        prev_ring_watermark_ = 0;
        logits = false;
    }
    void rollback(size_t new_len) {
        if (new_len > history.size())
            throw std::invalid_argument("prefix rollback exceeds history size");
        if (plan.capacity > plan.ring && ring_watermark_ > new_len &&
            ring_watermark_ - new_len > size_t(plan.ring - window)) {
            throw std::invalid_argument("prefix rollback exceeds SWA ring retention");
        }
        rollback_unchecked(new_len);
    }

    // Use only immediately after restoring SWA ring backup slots up to `new_len`.
    void rollback_restored_ring(size_t new_len) {
        if (new_len > history.size())
            throw std::invalid_argument("prefix rollback exceeds history size");
        rollback_unchecked(new_len);
        ring_watermark_ = std::max(prev_ring_watermark_, new_len);
    }

  private:
    void rollback_unchecked(size_t new_len) {
        size_t remaining = history.size() - new_len;
        while (remaining) {
            int remove = std::min<int>(remaining, chunks.back());
            remaining -= remove;
            chunks.back() -= remove;
            if (!chunks.back())
                chunks.pop_back();
        }
        history.resize(new_len);
        logits = false;
    }

  public:
    // Only for live, continuous target KV. The ring has window + chunk
    // slots (or the entire capacity), so the preceding SWA window survives
    // the last chunk. Never chain rewinds without forwarding the new suffix.
    // A cold prefill must have used exactly the same full chunks up to keep.
    bool rewind_last_chunk(const PrefixKey &requested, std::span<const int> prompt) {
        if (key != requested || position() <= plan.chunk)
            return false;
        int full = (position() - 1) / plan.chunk;
        int keep = full * plan.chunk;
        if (plan.capacity > plan.ring && ring_watermark_ > size_t(keep) &&
            ring_watermark_ - size_t(keep) > size_t(plan.ring - window)) {
            return false;
        }
        if (prompt.size() <= size_t(keep) ||
            !std::all_of(chunks.begin(), chunks.begin() + full,
                         [&](int n) { return n == plan.chunk; }) ||
            !std::equal(history.begin(), history.begin() + keep, prompt.begin()))
            return false;
        rollback(size_t(keep));
        return true;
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
    template <class Write> void forward(std::span<const int> ids, Write write) {
        if (!key)
            throw std::logic_error("prepare a prefix first");
        plan.validate(position(), ids);
        if (ids.size() > static_cast<size_t>(plan.chunk))
            throw std::invalid_argument("prefix write exceeds chunk size");
        try {
            logits = write(position(), ids);
            history.insert(history.end(), ids.begin(), ids.end());
            chunks.push_back(int(ids.size()));
            prev_ring_watermark_ = ring_watermark_;
            ring_watermark_ = std::max(ring_watermark_, history.size());
        } catch (...) {
            reset();
            throw;
        }
    }
};
} // namespace muse

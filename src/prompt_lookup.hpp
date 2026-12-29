#pragma once
#include "plan.hpp"
#include <array>
#include <bit>
#include <vector>

namespace muse {
// End positions form newest-first chains. The hash is only a bucket selector.
// At max_context, four head arrays + four link arrays + IDs use 36 MiB.
class PromptLookup {
    static constexpr std::array<int, 4> lengths{32, 16, 8, 4};
    std::array<std::vector<int>, 4> head, prev;
    std::vector<int> ids;
    unsigned mask;

    unsigned bucket(int end, int n) const {
        unsigned hash = 2166136261u;
        for (int i = end - n; i < end; ++i)
            hash = (hash ^ unsigned(ids[i])) * 16777619u;
        return (hash ^ (hash >> 16)) & mask;
    }

  public:
    explicit PromptLookup(int capacity) {
        if (capacity < 1 || capacity > max_context)
            throw std::invalid_argument("invalid lookup capacity");
        mask = std::bit_ceil(unsigned(capacity)) - 1;
        ids.reserve(capacity);
        for (int i = 0; i < 4; ++i) {
            head[i].resize(mask + 1);
            prev[i].reserve(capacity);
        }
    }

    void append(std::span<const int> committed) {
        if (committed.size() > ids.capacity() - ids.size())
            throw std::length_error("lookup capacity exceeded");
        for (int token : committed) {
            ids.push_back(token);
            int end = int(ids.size());
            for (int i = 0; i < 4; ++i) {
                if (end < lengths[i]) {
                    prev[i].push_back(0);
                    continue;
                }
                int &slot = head[i][bucket(end, lengths[i])];
                prev[i].push_back(slot);
                slot = end;
            }
        }
    }

    std::span<const int> draft() const {
        const int end = int(ids.size());
        for (int i = 0; i < 4; ++i) {
            int n = lengths[i];
            if (end < n + 3)
                continue;
            for (int p = prev[i][end - 1]; p; p = prev[i][p - 1]) {
                if (end - p >= 3 && std::equal(ids.end() - n, ids.end(), ids.begin() + p - n))
                    return std::span(ids).subspan(p, std::min(15, end - p));
            }
        }
        return {};
    }
};

enum class DraftSource { Target, Lookup, Assistant };
struct DraftChoice {
    DraftSource source = DraftSource::Target;
    int block = 1;
    bool operator==(const DraftChoice &) const = default;
};

class DraftCosts {
    struct Bucket {
        double ema[3][5]{};
        DraftChoice active{};
        int slow = 0, bypass = 0;
        double &cost(DraftChoice c) { return ema[int(c.source)][std::countr_zero(unsigned(c.block))]; }
    };
    // Attention cost changes at each long-context segment boundary. Do
    // not carry a short-context bypass or draft estimate into the next bin.
    Bucket bins[6]{};
    Bucket &bin(int pos) {
        return bins[(pos >= 32768) + (pos >= 65536) + (pos >= 131072) +
                    (pos >= 262144) + (pos >= 524288)];
    }

  public:
    bool bypassing(int pos) { return bin(pos).bypass > 0; }

    DraftChoice choose(int pos, int available, bool assistant, int max_block) {
        auto &b = bin(pos);
        if (!b.cost({}) || b.bypass)
            return {};
        DraftChoice best{};
        for (auto source : {DraftSource::Lookup, DraftSource::Assistant}) {
            for (int block : {16, 8, 4}) {
                if (block > max_block || (source == DraftSource::Lookup ? available < block - 1 : !assistant))
                    continue;
                DraftChoice c{source, block};
                if (!b.cost(c))
                    return c; // One calibration sample per viable arm.
                if (b.cost(c) < b.cost(best))
                    best = c;
            }
        }
        auto current = b.active;
        if (current.block > max_block || (current.source == DraftSource::Assistant && !assistant) ||
            (current.source == DraftSource::Lookup && available < current.block - 1))
            current = {};
        return b.cost(best) <= .95 * b.cost(current) ? best : current;
    }

    // Return whether this measurement calibrated a previously unseen arm.
    bool observe(int pos, DraftChoice c, double ms) {
        auto &b = bin(pos);
        auto &cost = b.cost(c);
        const bool calibration = !cost;
        cost = cost ? .75 * cost + .25 * ms : ms;
        b.active = c;
        if (c.source == DraftSource::Target) {
            b.slow = 0;
            if (b.bypass && --b.bypass == 0) {
                double target = cost;
                b = {};
                b.cost({}) = target;
            }
        } else if (ms > b.cost({})) {
            if (++b.slow == 2)
                b.bypass = 16;
        } else {
            b.slow = 0;
        }
        return calibration;
    }
};
} // namespace muse

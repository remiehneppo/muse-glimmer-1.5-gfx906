#include "attention.hpp"
#include "generation.hpp"
#include <cassert>
using namespace muse;

template <class F> void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    assert(false);
}

void check_ranges(int pos, int slots, bool local, int splits, const std::vector<int> &written = {}) {
    int t = local ? std::max(0, pos - window + 1) : 0;
    for (int i = 0; i < splits; ++i) {
        auto ranges = key_ranges(pos, slots, local, i, splits);
        assert(ranges.first.length > 0);
        assert(ranges.second.first == 0);
        for (auto span : {ranges.first, ranges.second}) {
            assert(span.first >= 0 && span.length >= 0 && span.first + span.length <= slots);
            assert(local || span.first == t || span.length == 0);
            if (!written.empty()) {
                for (int j = 0; j < span.length; ++j) {
                    assert(span.first + j == (t + j) % slots);
                    assert(written[span.first + j] == t + j);
                }
            }
            t += span.length;
        }
    }
    assert(t == pos + 1);
}

void check_ring(int c, int u) {
    Plan p(c, u);
    std::vector<int> slots(p.ring, -1);
    for (int start = 0; start < c; start += u) {
        int end = std::min(start + u, c);
        for (int t = start; t < end; ++t)
            slots[t % p.ring] = t;
        for (int t = start; t < end; ++t) {
            check_ranges(t, p.ring, true, 1, slots);
            check_ranges(t, p.ring, true, adaptive_splits(t).local, slots);
            if (t >= 7 && (t == start || t == end - 1))
                check_ranges(t, p.ring, true, 8, slots);
        }
    }
}

void check_adaptive_splits() {
    assert(prefill_splits(0) == 1);
    assert(prefill_splits(2047) == 1);
    assert(prefill_splits(2048) == 2);
    assert(prefill_splits(8192) == 5);
    assert(prefill_splits(max_context - 1) == 512);

    struct Threshold {
        int pos, local, global;
    };
    constexpr Threshold thresholds[] = {
        {0, 1, 1},       {32, 4, 4},      {512, 8, 8},      {1024, 16, 16},   {2048, 32, 32},
        {4096, 32, 64},  {16384, 32, 128}, {65536, 32, 256}, {262144, 32, 512},
    };
    for (size_t i = 0; i < std::size(thresholds); ++i) {
        const auto [start, local, global] = thresholds[i];
        int end = i + 1 < std::size(thresholds) ? thresholds[i + 1].pos : max_context;
        for (int pos = start; pos < end; ++pos) {
            auto splits = attention_splits(pos, 1, true);
            auto q4 = attention_splits(pos, 1, true, true);
            assert(q4.local == local);
            assert(q4.global == (pos >= 65536 && pos < 131072 ? 128 : global));
            assert(attention_splits(pos, 1, false, true) == attention_splits(pos, 1, false));
            auto original = attention_splits(pos, 1, false);
            assert(original.local == 1 && original.global == prefill_splits(pos));
            if (pos + 128 <= max_context) {
                auto chunk = attention_splits(pos, 128, true);
                assert(chunk == attention_splits(pos, 128, true, true));
                assert(chunk == attention_splits(pos, 128, false));
                assert(chunk.local == 1 && chunk.global == prefill_splits(pos + 127));
            }
            assert(splits.local == local && splits.global == global);
            assert(splits.local <= std::min(pos + 1, window));
            assert(splits.global <= pos + 1 && splits.global >= prefill_splits(pos));
        }
        for (int pos : {start, end - 1})
            check_ranges(pos, max_context, false, global);
    }

    // Local 1M wrap with chunk=1 (ring = window + 1) and chunk=512 (ring = window + 512).
    for (int u : {1, 512}) {
        Plan p(max_context, u);
        std::vector<int> ring(p.ring, -1);
        for (int t = max_context - window; t < max_context; ++t)
            ring[t % p.ring] = t;
        check_ranges(max_context - 1, p.ring, true, adaptive_splits(max_context - 1).local, ring);
    }
}

void check_generation() {
    int prompt[] = {200000, eot, 7};
    Plan p(10, 5);
    int appended[] = {200000, eot, 7, 42};
    int different[] = {200000, 1, 7};
    assert(extends(prompt, {}));
    assert(extends(prompt, prompt));
    assert(extends(appended, prompt));
    assert(!extends(prompt, appended));
    assert(!extends(different, prompt));
    for (int stop : {eos, eot, 13}) {
        int calls = 0;
        auto result = generate(p, prompt, 3, [&](std::span<const int> ids) {
            if (calls == 0)
                assert(ids.size() == 3 && ids[1] == eot);
            else
                assert(ids.size() == 1 && ids[0] == 13);
            ++calls;
            return stop;
        });
        assert(calls == (stop == 13 ? 3 : 1) && int(result.size()) == calls);
    }
    reject([&] {
        generate(p, prompt, 8, [](auto) {
            assert(false);
            return 0;
        });
    });
}

int main() {
    check_generation();
    check_adaptive_splits();
    for (int u : {1, 5, 64, 511, 512})
        check_ring(8193, u);
    check_ring(2049, 1);
    check_ring(7, 7);
    for (int pos : {0, 1, 2047, 2048, 2049, 4097, 8192, 131071, max_context - 1}) {
        check_ranges(pos, max_context, false, 1);
        check_ranges(pos, max_context, false, prefill_splits(pos));
        check_ranges(pos, max_context, false, adaptive_splits(pos).global);
    }

    reject([] { Plan(0, 1); });
    reject([] { Plan(max_context + 1, 1); });
    reject([] { Plan(3, 4); });
    reject([] { Plan(512, 0); });
    reject([] { Plan(1024, 513); });
    int invalid[] = {vocab};
    reject([&] { Plan(32, 4).validate(0, invalid); });
}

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
            if (t >= 7 && (t == start || t == end - 1))
                check_ranges(t, p.ring, true, 8, slots);
        }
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
    for (int u : {1, 5, 64, 511, 512})
        check_ring(8193, u);
    check_ring(7, 7);
    for (int pos : {0, 1, 2047, 2048, 2049, 4097, 8192, 131071, max_context - 1}) {
        check_ranges(pos, max_context, false, 1);
        check_ranges(pos, max_context, false, decode_splits(pos));
    }

    reject([] { Plan(0, 1); });
    reject([] { Plan(max_context + 1, 1); });
    reject([] { Plan(3, 4); });
    reject([] { Plan(512, 0); });
    reject([] { Plan(1024, 513); });
    int invalid[] = {vocab};
    reject([&] { Plan(32, 4).validate(0, invalid); });
}

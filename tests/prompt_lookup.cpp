#include "speculative_scheduler.hpp"
#include <cassert>
#include <numeric>

using namespace muse;
int main() {
    PromptLookup lookup(128);
    std::vector<int> text(50);
    std::iota(text.begin(), text.end(), 0);
    lookup.append(text);
    assert(lookup.draft().empty());
    // A recent shorter match loses to the earlier 32-token match.
    lookup.append(std::span(text).subspan(28, 4));
    lookup.append(std::array{90, 91, 92});
    lookup.append(std::span(text).first(32));
    auto draft = lookup.draft();
    assert(draft.size() == 15 && draft.front() == 32 && draft.back() == 46);
    lookup.append(std::array{101, 102, 103, 28, 29, 30, 31});
    assert(lookup.draft().front() == 101);
    // A rollback does not publish the proposed continuation.
    lookup.append(std::array{66});
    assert(lookup.draft().empty());
    PromptLookup reset(8);
    reset.append(std::array{28, 29, 30, 31});
    assert(reset.draft().empty());
    reset.append(std::array{28, 29, 30, 31});
    assert(reset.draft().size() == 4);
    try {
        reset.append(std::array{42});
        assert(false);
    } catch (const std::length_error &) {}

    DraftCosts policy;
    DraftChoice target{}, copy{DraftSource::Lookup, 4}, assistant{DraftSource::Assistant, 4};
    assert(policy.choose(0, 3, true, 4) == target);
    assert(policy.observe(0, target, 20));
    assert(!policy.observe(1, target, 20));
    assert(policy.choose(1, 3, true, 4) == copy);
    policy.observe(1, copy, 24);
    assert(policy.choose(2, 3, true, 4) == assistant);
    policy.observe(2, assistant, 28);
    for (int i = 0; i < 16; ++i) {
        assert(policy.bypassing(3 + i));
        assert(policy.choose(3 + i, 3, true, 4) == target);
        policy.observe(3 + i, target, 20);
    }
    assert(!policy.bypassing(19));
    assert(policy.choose(19, 3, true, 4) == copy);
    assert(policy.observe(19, copy, 10));
    policy.observe(20, assistant, 10.4);
    assert(policy.choose(21, 3, true, 4) == assistant); // <5% difference
    policy.observe(21, assistant, 15);
    assert(policy.choose(22, 3, true, 4) == copy);
    assert(policy.choose(32768, 3, true, 4) == target);
    assert(policy.choose(23, 0, true, 4) == assistant);
    assert(policy.choose(23, 0, false, 4) == target);
    for (int pos : {131072, 262144, 524288}) {
        assert(policy.choose(pos, 3, true, 4) == target);
        policy.observe(pos, target, 35);
        policy.observe(pos, copy, 15);
        assert(policy.choose(pos + 1, 3, false, 4) == copy);
    }
}

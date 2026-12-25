#include "pipeline.hpp"
#include <array>
#include <cassert>
#include <type_traits>

namespace {

struct Item {
    unsigned g;
    unsigned tag;
};
static_assert(std::is_trivial_v<Item>);

constexpr unsigned tag_for(unsigned g) { return g * 2654435761u ^ 0x9e3779b9u; }

template <unsigned Groups, unsigned Unroll, unsigned Prefetch> void check() {
    std::array<bool, Groups> loaded{};
    std::array<bool, Groups> consumed{};
    unsigned next = 0;

    auto load = [&](unsigned g) {
        assert(g < Groups && !loaded[g]);
        loaded[g] = true;
        return Item{g, tag_for(g)};
    };
    auto consume = [&](unsigned g, Item v) {
        assert(g < Groups && g == next && !consumed[g]);
        assert(v.g == g && v.tag == tag_for(g));
        assert(loaded[g]);
        if (g + Prefetch < Groups)
            assert(loaded[g + Prefetch]);
        // Loading the entire row up front would pass a minimum-depth check.
        if (g + Prefetch + 1 < Groups)
            assert(!loaded[g + Prefetch + 1]);
        consumed[g] = true;
        ++next;
    };

    muse::pipeline<Groups, Unroll, Prefetch>(load, consume);

    assert(next == Groups);
    for (unsigned g = 0; g < Groups; ++g)
        assert(loaded[g] && consumed[g]);
}

template <unsigned Groups, unsigned Unroll> void check_prefetches() {
    check<Groups, Unroll, 0>();
    check<Groups, Unroll, 1>();
    check<Groups, Unroll, 2>();
}

template <unsigned Groups> void check_group() {
    check_prefetches<Groups, 1>();
    check_prefetches<Groups, 2>();
    check_prefetches<Groups, 4>();
}

} // namespace

int main() {
    check_group<16>();
    check_group<26>();
    check_group<78>();
}

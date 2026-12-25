#pragma once

namespace muse {
// Keep the lookahead in registers. Only the main loop issues future loads.
// The epilogue drains the queue without reading beyond the last group.
template <unsigned Groups, unsigned Unroll, unsigned Prefetch, class Load, class Consume>
#ifdef __HIP__
__host__ __device__
#endif
inline void pipeline(Load load, Consume consume) {
    static_assert(Unroll == 1 || Unroll == 2 || Unroll == 4);
    static_assert(Prefetch <= 2 && Groups >= Prefetch);
    constexpr unsigned remaining = Groups - Prefetch;
    constexpr unsigned end = remaining - remaining % Unroll;
    using Tile = decltype(load(0u));
    Tile queue[Prefetch + 1];
    for (unsigned i = 0; i < Prefetch; ++i)
        queue[i] = load(i);
    auto advance = [&](unsigned g) {
        queue[Prefetch] = load(g + Prefetch);
        consume(g, queue[0]);
        for (unsigned i = 0; i < Prefetch; ++i)
            queue[i] = queue[i + 1];
    };
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
    for (unsigned g = 0; g < end; g += Unroll) {
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (unsigned j = 0; j < Unroll; ++j)
            advance(g + j);
    }
    for (unsigned g = end; g < remaining; ++g)
        advance(g);
    for (unsigned i = 0; i < Prefetch; ++i)
        consume(remaining + i, queue[i]);
}
} // namespace muse

#pragma once
#include "bench_stats.hpp"
#include "catalog.hpp"
#include "group_dot.hpp"
#include <bit>
#include <cstdint>

namespace muse {
struct Params {
    _Float16 scale, offset;
};
static_assert(sizeof(Params) == 4 && std::endian::native == std::endian::little);
} // namespace muse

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

// On disk, each row owns consecutive 256-element groups. In VRAM a wave
// reading the same group of eight adjacent rows should fetch adjacent bytes.
constexpr unsigned kProjectionRows = 128;
template <unsigned Rows>
#ifdef __HIPCC__
__host__ __device__
#endif
    constexpr unsigned weight_group(unsigned row, unsigned groups, unsigned g) {
    return row / Rows * (Rows * groups) + g * Rows + row % Rows;
}
} // namespace muse

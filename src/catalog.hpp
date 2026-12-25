#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace muse {
enum Mode { Meta, Grouped, Lut, GroupedRow };
constexpr std::array modes{Meta, Grouped, Lut};
constexpr std::array names{"meta", "grouped", "bf16_lut", "grouped_row"};
constexpr std::string_view gemv_layout = "mi50-v1", gemv_dtype = "w4a8-f32";

struct Shape {
    std::string_view op;
    unsigned n, k;
};
constexpr std::array shapes{
    Shape{"qkvg", 8704, 6656}, Shape{"o", 6656, 4096}, Shape{"gate_up", 39936, 6656},
    Shape{"down", 6656, 19968}, Shape{"head", 202048, 6656},
};

constexpr const Shape *find_shape(unsigned m, unsigned n, unsigned k) {
    if (m == 1)
        for (const auto &s : shapes)
            if (s.n == n && s.k == k)
                return &s;
    return nullptr;
}

struct Request {
    unsigned m, n, k;
    std::string_view layout = gemv_layout, dtype = gemv_dtype;
    uintptr_t codes = 0, params = 0, a = 0, sums = 0, out = 0;
};

struct Kernel {
    std::string_view id;
    Mode mode;
    unsigned lanes, alignment;
    bool tiled;
    constexpr bool operator==(const Kernel &) const = default;
};

constexpr Kernel meta_kernel{"gemv.meta.v1", Meta, 32, 4, false};
constexpr Kernel grouped_kernel{"gemv.grouped.v1", Grouped, 32, 4, false};
constexpr Kernel lut_kernel{"gemv.bf16_lut.v1", Lut, 32, 4, false};
constexpr Kernel row_kernel{"gemv.grouped_row.v1", GroupedRow, 32, 4, false};
constexpr Kernel tile8{"gemv.grouped.tile8.v1", Grouped, 8, 16, true};
constexpr Kernel tile16{"gemv.grouped.tile16.v1", Grouped, 16, 8, true};
constexpr Kernel tile32{"gemv.grouped.tile32.v1", Grouped, 32, 4, true};
constexpr Kernel tile64{"gemv.grouped.tile64.v1", Grouped, 64, 4, true};
constexpr std::array catalog{meta_kernel, grouped_kernel, lut_kernel, row_kernel,
                             tile8, tile16, tile32, tile64};

constexpr bool valid_catalog(std::span<const Kernel> entries) {
    if (entries.size() != catalog.size())
        return false;
    for (const auto &expected : catalog) {
        unsigned matches = 0;
        for (const auto &entry : entries) {
            if (entry.id != expected.id)
                continue;
            if (entry.id.empty() || entry != expected)
                return false;
            ++matches;
        }
        if (matches != 1)
            return false;
    }
    return true;
}
static_assert(valid_catalog(catalog));

constexpr bool compatible(const Kernel &kernel, const Request &r) {
    auto aligned = [](uintptr_t ptr, unsigned bytes) { return ptr && ptr % bytes == 0; };
    if (!find_shape(r.m, r.n, r.k) || r.layout != gemv_layout || r.dtype != gemv_dtype)
        return false;
    for (const auto &entry : catalog)
        if (entry == kernel)
            return aligned(r.codes, entry.alignment) && aligned(r.params, 4) &&
                   aligned(r.a, 4) && aligned(r.sums, 4) && aligned(r.out, 4);
    return false;
}

constexpr const Kernel *resolve(std::string_view id, const Request &r) {
    for (const auto &entry : catalog)
        if (entry.id == id)
            return compatible(entry, r) ? &entry : nullptr;
    return compatible(catalog.front(), r) ? &catalog.front() : nullptr;
}
} // namespace muse

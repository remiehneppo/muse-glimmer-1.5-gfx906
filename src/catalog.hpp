#pragma once
#include <array>
#include <string_view>

namespace muse {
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
} // namespace muse

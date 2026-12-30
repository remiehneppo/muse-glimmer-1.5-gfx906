#include "a8.hpp"
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <cstdint>
#include <limits>
#include <type_traits>

static_assert(std::is_same_v<decltype(muse::a8_scale(0.0f)), float>);
static_assert(std::is_same_v<decltype(muse::a8_code(0.0f, 1.0f)), std::int8_t>);

namespace {

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float fmax = std::numeric_limits<float>::max();
constexpr float min_scale = 0x1p-24f;

void check_scale_half(float mid, float lo, float hi, float tie) {
    float amax = 127.0f * mid;
    assert(muse::a8_scale(std::nextafter(amax, 0.0f)) == lo);
    assert(muse::a8_scale(amax) == tie);
    assert(muse::a8_scale(std::nextafter(amax, inf)) == hi);
}

void check_code_scale(float s) {
    assert(muse::a8_code(0.0f, s) == 0 && muse::a8_code(-0.0f, s) == 0);
    assert(muse::a8_code(std::nextafter(0.0f, 1.0f), s) == 0);
    assert(muse::a8_code(std::nextafter(0.0f, -1.0f), s) == 0);
    for (int k = 0; k <= 126; ++k) {
        int even = (k % 2 == 0) ? k : (k + 1);
        float v = (static_cast<float>(k) + 0.5f) * s;
        assert(muse::a8_code(std::nextafter(v, -inf), s) == k);
        assert(muse::a8_code(v, s) == even);
        assert(muse::a8_code(std::nextafter(v, inf), s) == k + 1);
        assert(muse::a8_code(std::nextafter(-v, -inf), s) == -(k + 1));
        assert(muse::a8_code(-v, s) == -even);
        assert(muse::a8_code(std::nextafter(-v, inf), s) == -k);
    }
    for (float q : {127.0f, 127.5f, 128.0f, 129.0f}) {
        assert(muse::a8_code(q * s, s) == 127);
        assert(muse::a8_code(-q * s, s) == -127);
    }
    assert(muse::a8_code(std::nextafter(127.0f * s, inf), s) == 127);
    assert(muse::a8_code(std::nextafter(-127.0f * s, -inf), s) == -127);
    assert(muse::a8_code(fmax, s) == (std::isfinite(fmax / s) ? 127 : 0) && muse::a8_code(-fmax, s) == (std::isfinite(fmax / s) ? -127 : 0));
    assert(muse::a8_code(inf, s) == 0 && muse::a8_code(-inf, s) == 0);
    assert(muse::a8_code(std::numeric_limits<float>::quiet_NaN(), s) == 0);
}

} // namespace

int main() {
    assert(muse::a8_scale(1e8f) == 65504.0f);
    assert(muse::a8_code(std::numeric_limits<float>::quiet_NaN(), 1.0f) == 0);
    assert(muse::a8_code(inf, 1.0f) == 0);
    assert(muse::a8_scale(0.0f) == min_scale);
    assert(muse::a8_scale(std::nextafter(0.0f, 1.0f)) == min_scale);
    assert(muse::a8_scale(127.0f * 0x1p-25f) == min_scale);
    assert(muse::a8_scale(std::nextafter(127.0f * min_scale, 0.0f)) == min_scale);
    assert(muse::a8_scale(127.0f * min_scale) == min_scale);
    assert(muse::a8_scale(std::nextafter(127.0f * min_scale, inf)) == min_scale);
    assert(muse::a8_scale(127.0f * 65504.0f) == 65504.0f);

    check_scale_half(0x1.8p-24f, 0x1p-24f, 0x1p-23f, 0x1p-23f);
    check_scale_half(0x1.4p-23f, 0x1p-23f, 0x1.8p-23f, 0x1p-23f);
    check_scale_half(0x1.ffcp-15f, 0x1.ff8p-15f, 0x1p-14f, 0x1p-14f);
    check_scale_half(0x1.002p0f, 0x1p0f, 0x1.004p0f, 0x1p0f);
    check_scale_half(0x1.006p0f, 0x1.004p0f, 0x1.008p0f, 0x1.008p0f);
    check_scale_half(0x1.ffap15f, 0x1.ff8p15f, 0x1.ffcp15f, 0x1.ff8p15f);

    for (float s : {min_scale, 1.0f, 1.5f, 65504.0f})
        check_code_scale(s);
}

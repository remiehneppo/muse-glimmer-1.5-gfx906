#include "bench_stats.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace muse;

namespace {
template <class F> void reject(F f) {
    try {
        (void)f();
    } catch (const std::invalid_argument &) {
        return;
    }
    assert(false);
}

bool near(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

void check_timing() {
    auto single = timing({42.5});
    assert(single.p50 == 42.5 && single.p95 == 42.5);

    auto two = timing({20.0, 10.0});
    assert(near(two.p50, 15.0));
    assert(near(two.p95, 19.5));

    auto unsorted = timing({5.0, 1.0, 4.0, 2.0, 3.0});
    assert(near(unsorted.p50, 3.0));
    assert(near(unsorted.p95, 4.8));

    std::vector<double> twenty_one;
    for (int i = 20; i >= 0; --i)
        twenty_one.push_back(static_cast<double>(i + 1));
    auto exact = timing(twenty_one);
    assert(near(exact.p50, 11.0));
    assert(near(exact.p95, 20.0));

    double nan = std::numeric_limits<double>::quiet_NaN();
    double inf = std::numeric_limits<double>::infinity();
    reject([] { return timing({}); });
    reject([] { return timing({0.0}); });
    reject([] { return timing({1.0, -0.0}); });
    reject([] { return timing({1.0, -2.0}); });
    reject([&] { return timing({1.0, nan}); });
    reject([&] { return timing({inf}); });
    reject([&] { return timing({-inf}); });
}

void check_error() {
    auto zero_exact = error({0.0f, -0.0f}, {-0.0f, 0.0f});
    assert(zero_exact.rel_l2 == 0.0 && zero_exact.max_abs == 0.0);

    auto zero_ref = error({0.5f, -2.25f, 1.0f}, {0.0f, 0.0f, 0.0f});
    assert(zero_ref.max_abs == 2.25);
    assert(zero_ref.rel_l2 == 2.25);

    auto nonzero = error({3.0f, 5.0f}, {3.0f, 1.0f});
    assert(near(nonzero.max_abs, 4.0));
    assert(near(nonzero.rel_l2, 4.0 / std::sqrt(10.0)));

    float max_f = std::numeric_limits<float>::max();
    auto extreme = error({max_f}, {-max_f});
    assert(std::isfinite(extreme.rel_l2) && std::isfinite(extreme.max_abs));
    assert(near(extreme.rel_l2, 2.0));
    assert(near(extreme.max_abs, 2.0 * static_cast<double>(max_f)));

    float nan = std::numeric_limits<float>::quiet_NaN();
    float inf = std::numeric_limits<float>::infinity();
    reject([] { return error({}, {}); });
    reject([] { return error({1.0f}, {1.0f, 2.0f}); });
    reject([&] { return error({nan}, {1.0f}); });
    reject([&] { return error({1.0f}, {nan}); });
    reject([&] { return error({inf}, {1.0f}); });
    reject([&] { return error({1.0f}, {-inf}); });
}

void check_json_string() {
    assert(json_string("") == "\"\"");
    assert(json_string("plain/text 123") == "\"plain/text 123\"");
    assert(json_string("quote\" backslash\\") == "\"quote\\\" backslash\\\\\"");
    assert(json_string("\b\f\n\r\t") == "\"\\b\\f\\n\\r\\t\"");

    std::string_view nul_ctrl("\x00\x01\x1f", 3);
    assert(json_string(nul_ctrl) == "\"\\u0000\\u0001\\u001f\"");

    // Non-ASCII UTF-8 bytes must pass through unchanged.
    assert(json_string("m\xc3\xa1y") == "\"m\xc3\xa1y\"");
    // Ensure ASCII DEL (0x7f) is not treated as a control escape.
    assert(json_string(std::string_view("\x7f", 1)) == "\"\x7f\"");
}
} // namespace

int main() {
    check_timing();
    check_error();
    check_json_string();
}

#include "down.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

constexpr std::size_t kSize = 6656;
constexpr std::size_t kGroupRows = 4;
constexpr std::size_t kPartials = kSize / kGroupRows;
constexpr float kEps = 1e-8f;

static_assert(kSize % kGroupRows == 0);

bool near(float actual, float expected, float rtol = 1e-5f, float atol = 0.0f) {
    if (!std::isfinite(actual) || !std::isfinite(expected))
        return false;
    const float diff = std::fabs(actual - expected);
    const float scale = std::max(std::fabs(actual), std::fabs(expected));
    return diff <= atol + rtol * scale;
}

void expect_invalid(const std::vector<float> &down, const std::vector<float> &weight,
                    const std::vector<float> &residual) {
    bool rejected = false;
    try {
        (void)muse::down_cpu(down, weight, residual);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}

void check_against_reference(const std::vector<float> &down, const std::vector<float> &weight,
                             const std::vector<float> &residual, float rtol = 1e-5f) {
    const auto res = muse::down_cpu(down, weight, residual);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(res.mean_square)>, float>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(res.norm)>, std::vector<float>>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(res.output)>, std::vector<float>>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(res.partial)>, std::vector<float>>);

    assert(res.norm.size() == kSize);
    assert(res.output.size() == kSize);
    assert(res.partial.size() == kPartials);

    double total_sq = 0.0;
    for (std::size_t p = 0; p < kPartials; ++p) {
        double group_sq = 0.0;
        for (std::size_t k = 0; k < kGroupRows; ++k) {
            const double d = static_cast<double>(down[p * kGroupRows + k]);
            group_sq += d * d;
        }
        const float expected_partial = static_cast<float>(group_sq);
        assert(near(res.partial[p], expected_partial, rtol));
        total_sq += group_sq;
    }

    const float expected_ms = static_cast<float>(total_sq / static_cast<double>(kSize));
    assert(near(res.mean_square, expected_ms, rtol));

    const float denom = std::sqrt(expected_ms + kEps);
    for (std::size_t i = 0; i < kSize; ++i) {
        const float expected_norm = (down[i] / denom) * (1.0f + weight[i]);
        const float expected_out = residual[i] + expected_norm;
        assert(near(res.norm[i], expected_norm, rtol));
        assert(near(res.output[i], expected_out, rtol));
        assert(near(res.output[i], residual[i] + res.norm[i], rtol));
    }
}

void test_zero() {
    const std::vector<float> down(kSize, 0.0f);
    std::vector<float> weight(kSize);
    std::vector<float> residual(kSize);
    for (std::size_t i = 0; i < kSize; ++i) {
        static constexpr float kWeights[4] = {-1.0f, 0.0f, 0.5f, -0.25f};
        weight[i] = kWeights[i % 4];
        residual[i] = 0.25f * static_cast<float>(static_cast<int>(i % 7) - 3) + 0.125f;
    }

    const auto res = muse::down_cpu(down, weight, residual);
    assert(res.norm.size() == kSize);
    assert(res.output.size() == kSize);
    assert(res.partial.size() == kPartials);
    assert(res.mean_square == 0.0f);
    for (float p : res.partial)
        assert(p == 0.0f);
    for (std::size_t i = 0; i < kSize; ++i) {
        assert(res.norm[i] == 0.0f);
        assert(res.output[i] == residual[i]);
    }
}

void test_last_row_peak() {
    std::vector<float> down(kSize);
    std::vector<float> weight(kSize);
    std::vector<float> residual(kSize);
    for (std::size_t i = 0; i < kSize; ++i) {
        down[i] = (i % 2 == 0 ? 0.25f : -0.5f);
        weight[i] = (i % 3 == 0 ? -0.25f : (i % 3 == 1 ? 0.0f : 0.5f));
        residual[i] = (i % 5 == 0 ? -1.25f : 0.75f);
    }
    down[kSize - 1] = 128.0f;

    const auto res = muse::down_cpu(down, weight, residual);
    check_against_reference(down, weight, residual);

    const float expected_last_partial = 0.25f * 0.25f + 0.5f * 0.5f + 0.25f * 0.25f + 128.0f * 128.0f;
    const float expected_prev_partial = 2.0f * (0.25f * 0.25f + 0.5f * 0.5f);
    assert(near(res.partial[kPartials - 1], expected_last_partial));
    assert(near(res.partial[kPartials - 2], expected_prev_partial));
    assert(res.norm[kSize - 1] > 10.0f);
    assert(near(res.output[kSize - 1], residual[kSize - 1] + res.norm[kSize - 1]));
}

void test_epsilon_sensitive() {
    std::vector<float> down(kSize);
    std::vector<float> weight(kSize);
    std::vector<float> residual(kSize);
    for (std::size_t i = 0; i < kSize; ++i) {
        down[i] = (i % 2 == 0 ? 1e-4f : -1e-4f);
        static constexpr float kWeights[4] = {0.0f, -0.5f, 0.5f, -1.0f};
        weight[i] = kWeights[i % 4];
        residual[i] = (i % 4 == 3 ? 2.5f : -0.5f);
    }

    const auto res = muse::down_cpu(down, weight, residual);
    check_against_reference(down, weight, residual);

    // mean_square == 1e-8f == kEps, so denom == sqrtf(2e-8f) instead of 1e-4f or ~1e-3f.
    const float expected_0 = 1e-4f / std::sqrt(1e-8f + kEps);
    assert(near(res.norm[0], expected_0));
    assert(std::fabs(res.norm[0] - 1.0f) > 0.2f);
    assert(std::fabs(res.norm[0] - 0.1f) > 0.5f);
    assert(near(res.norm[1], -0.5f * expected_0));
    assert(near(res.norm[2], 1.5f * expected_0));
    assert(res.norm[3] == 0.0f);
    assert(res.output[3] == residual[3]);
}

void test_centered_weight_and_residual_once() {
    std::vector<float> down(kSize);
    std::vector<float> weight(kSize);
    std::vector<float> residual(kSize);
    static constexpr float kLaneVals[4] = {1.0f, -2.0f, 0.5f, -1.5f};
    static constexpr float kWeights[6] = {-1.5f, -1.0f, -0.25f, 0.0f, 0.25f, 0.75f};

    for (std::size_t p = 0; p < kPartials; ++p) {
        const float group_scale = 0.5f * static_cast<float>((p % 5) + 1);
        for (std::size_t k = 0; k < kGroupRows; ++k) {
            const std::size_t i = p * kGroupRows + k;
            down[i] = group_scale * kLaneVals[k];
            weight[i] = kWeights[i % 6];
            residual[i] = 3.0f * (i % 2 == 0 ? 1.0f : -1.0f) + 0.125f * static_cast<float>(i % 9);
        }
    }

    const auto res = muse::down_cpu(down, weight, residual);
    check_against_reference(down, weight, residual);

    // Check centered weight (1 + w) and single residual addition at key weight values.
    const float denom = std::sqrt(res.mean_square + kEps);
    // i = 0: w = -1.5f -> (1 + w) = -0.5f (sign flips)
    assert(near(res.norm[0], -0.5f * (down[0] / denom)));
    // i = 1: w = -1.0f -> (1 + w) = 0.0f (output is purely residual)
    assert(res.norm[1] == 0.0f);
    assert(res.output[1] == residual[1]);
    // i = 3: w = 0.0f -> (1 + w) = 1.0f (identity weight)
    assert(near(res.norm[3], down[3] / denom));
    // Verify residual was added once, not dropped or doubled.
    assert(std::fabs(res.output[0] - res.norm[0]) > 2.0f);
    assert(std::fabs(res.output[0] - (res.norm[0] + 2.0f * residual[0])) > 2.0f);
}

void test_invalid_inputs() {
    const std::vector<float> valid(kSize, 0.25f);
    const std::vector<float> short_vec(kSize - 1, 0.25f);
    const std::vector<float> long_vec(kSize + 1, 0.25f);
    const std::vector<float> empty_vec;

    for (const auto &bad : {empty_vec, short_vec, long_vec}) {
        expect_invalid(bad, valid, valid);
        expect_invalid(valid, bad, valid);
        expect_invalid(valid, valid, bad);
    }

    auto overflow = valid;
    overflow.back() = std::numeric_limits<float>::max();
    expect_invalid(overflow, valid, valid);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    for (float bad_val : {qnan, pinf, ninf}) {
        for (std::size_t idx : {std::size_t{0}, kSize - 1}) {
            std::vector<float> bad = valid;
            bad[idx] = bad_val;
            expect_invalid(bad, valid, valid);
            expect_invalid(valid, bad, valid);
            expect_invalid(valid, valid, bad);
        }
    }
}

} // namespace

int main() {
    test_zero();
    test_last_row_peak();
    test_epsilon_sensitive();
    test_centered_weight_and_residual_once();
    test_invalid_inputs();
}

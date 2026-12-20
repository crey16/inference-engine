// Unit tests for src/ops.cpp: each operation on inputs small enough to check
// by hand, plus the properties the forward pass depends on.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "ops.h"

namespace engine {
namespace {

// REVIEW(float-compare): Never compare floats with ==. Two correct programs
// that add the same numbers in a different order get slightly different
// results. EXPECT_NEAR(a, b, tol) passes when |a - b| <= tol. The tolerance
// says how much rounding you accept: here 1e-5 for a handful of operations.
constexpr float kTol = 1e-5f;

Matrix make(size_t rows, size_t cols, std::vector<float> values) {
    Matrix m(rows, cols);
    m.data = std::move(values);
    return m;
}

// The SIMD dot product handles 16, then 4, then 1 element at a time, so every
// length from 0 to 100 exercises a different mix of those paths.
TEST(Dot, AllLengthsMatchDoublePrecision) {
    std::vector<float> a(100), b(100);
    for (size_t i = 0; i < 100; ++i) {
        a[i] = std::sin(0.7f * static_cast<float>(i) + 0.3f);
        b[i] = std::cos(1.3f * static_cast<float>(i));
    }
    for (size_t n = 0; n <= 100; ++n) {
        double expected = 0.0;
        for (size_t i = 0; i < n; ++i) expected += double(a[i]) * double(b[i]);
        EXPECT_NEAR(dot(a.data(), b.data(), n), expected, 1e-5) << "n = " << n;
    }
}

TEST(Dot, MatchesHandComputation) {
    const float a[] = {1, 2, 3};
    const float b[] = {4, 5, 6};
    EXPECT_FLOAT_EQ(dot(a, b, 3), 32.0f);  // 4 + 10 + 18
}

// REVIEW(test-design): The input is deliberately not square (2 tokens, 3
// features in, 2 out) and W's rows are all different. With a square, symmetric
// W, a bug that reads W transposed would still pass. Pick test inputs that make
// each plausible bug produce a different answer.
TEST(Linear, MatchesHandComputation) {
    const Matrix x = make(2, 3, {1, 2, 3,
                                 4, 5, 6});
    const float W[] = {1.0f, 0.0f, -1.0f,    // output 0
                       0.5f, 1.0f, 2.0f};    // output 1
    const Matrix y = linear(x, W, 2);
    ASSERT_EQ(y.rows, 2u);
    ASSERT_EQ(y.cols, 2u);
    EXPECT_NEAR(y.row(0)[0], -2.0f, kTol);   // 1 - 3
    EXPECT_NEAR(y.row(0)[1], 8.5f, kTol);    // 0.5 + 2 + 6
    EXPECT_NEAR(y.row(1)[0], -2.0f, kTol);   // 4 - 6
    EXPECT_NEAR(y.row(1)[1], 19.0f, kTol);   // 2 + 5 + 12
}

TEST(Linear, OutputWidthCanDifferFromInput) {
    const Matrix x = make(1, 3, {1, 2, 3});
    const float W[] = {1, 1, 1};
    const Matrix y = linear(x, W, 1);
    ASSERT_EQ(y.cols, 1u);
    EXPECT_NEAR(y.row(0)[0], 6.0f, kTol);
}

TEST(RmsNorm, MatchesHandComputation) {
    // Row [3, 4]: mean of squares = (9 + 16) / 2 = 12.5, rms = sqrt(12.5).
    const Matrix x = make(1, 2, {3, 4});
    const float weight[] = {1.0f, 2.0f};
    const Matrix y = rmsnorm(x, weight, 0.0f);
    const float rms = std::sqrt(12.5f);
    EXPECT_NEAR(y.row(0)[0], 3.0f / rms, kTol);
    EXPECT_NEAR(y.row(0)[1], 2.0f * 4.0f / rms, kTol);
}

TEST(RmsNorm, RowsAreIndependent) {
    const Matrix x = make(2, 2, {3, 4,
                                 30, 40});
    const float weight[] = {1.0f, 1.0f};
    const Matrix y = rmsnorm(x, weight, 0.0f);
    // Scaling a row by 10 does not change its normalized values.
    EXPECT_NEAR(y.row(0)[0], y.row(1)[0], kTol);
    EXPECT_NEAR(y.row(0)[1], y.row(1)[1], kTol);
}

TEST(RmsNorm, EpsilonPreventsDivisionByZero) {
    const Matrix x = make(1, 3, {0, 0, 0});
    const float weight[] = {1, 1, 1};
    const Matrix y = rmsnorm(x, weight, 1e-5f);
    for (float v : y.data) EXPECT_EQ(v, 0.0f);  // not NaN
}

TEST(Softmax, MatchesHandComputation) {
    float x[] = {1, 2, 3};
    softmax(x, 3);
    EXPECT_NEAR(x[0], 0.09003057f, kTol);
    EXPECT_NEAR(x[1], 0.24472847f, kTol);
    EXPECT_NEAR(x[2], 0.66524096f, kTol);
}

TEST(Softmax, LargeScoresDoNotOverflow) {
    // exp(1000) is infinity in float. Without subtracting the max first this
    // would produce NaN. Shifting every score by a constant changes nothing.
    float x[] = {1000, 1001, 1002};
    softmax(x, 3);
    EXPECT_NEAR(x[0], 0.09003057f, kTol);
    EXPECT_NEAR(x[1], 0.24472847f, kTol);
    EXPECT_NEAR(x[2], 0.66524096f, kTol);
}

TEST(Softmax, SingleElementIsOne) {
    float x[] = {-7.5f};
    softmax(x, 1);
    EXPECT_FLOAT_EQ(x[0], 1.0f);
}

TEST(Silu, KnownValues) {
    EXPECT_FLOAT_EQ(silu(0.0f), 0.0f);
    EXPECT_NEAR(silu(1.0f), 0.7310586f, kTol);     // 1 * sigmoid(1)
    EXPECT_NEAR(silu(-1.0f), -0.2689414f, kTol);
    EXPECT_NEAR(silu(-50.0f), 0.0f, kTol);          // large negative -> 0
    EXPECT_NEAR(silu(50.0f), 50.0f, kTol);          // large positive -> x
}

// The model computes inv_freq[i] = 1 / theta^(2i / head_dim).
std::vector<float> rope_freqs(size_t head_dim, float theta = 10000.0f) {
    std::vector<float> f(head_dim / 2);
    for (size_t i = 0; i < f.size(); ++i)
        f[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    return f;
}

TEST(Rope, RotatesOnePairByPosTimesFrequency) {
    // head_dim 2: one pair (vec[0], vec[1]), frequency 1, position 1 -> angle 1.
    float vec[] = {1.0f, 0.0f};
    const float inv_freq[] = {1.0f};
    apply_rope(vec, 2, 1, inv_freq);
    EXPECT_NEAR(vec[0], std::cos(1.0f), kTol);
    EXPECT_NEAR(vec[1], std::sin(1.0f), kTol);
}

TEST(Rope, PositionZeroChangesNothing) {
    const auto freqs = rope_freqs(8);
    std::vector<float> vec = {0.3f, -1.2f, 0.5f, 2.0f, -0.7f, 0.1f, 1.1f, -0.4f};
    const std::vector<float> before = vec;
    apply_rope(vec.data(), 8, 0, freqs.data());
    for (size_t i = 0; i < vec.size(); ++i) EXPECT_NEAR(vec[i], before[i], kTol);
}

TEST(Rope, PreservesLength) {
    // A rotation never changes a vector's length.
    const auto freqs = rope_freqs(8);
    std::vector<float> vec = {0.3f, -1.2f, 0.5f, 2.0f, -0.7f, 0.1f, 1.1f, -0.4f};
    const float before = dot(vec.data(), vec.data(), 8);
    apply_rope(vec.data(), 8, 37, freqs.data());
    EXPECT_NEAR(dot(vec.data(), vec.data(), 8), before, 1e-4f);
}

// REVIEW(rope-relative): This is the property RoPE exists for. Rotate a query
// at position m and a key at position n: their dot product depends only on
// m - n. So (5, 2) and (13, 10), both 3 apart, must give the same score.
TEST(Rope, ScoreDependsOnlyOnRelativePosition) {
    const auto freqs = rope_freqs(8);
    const std::vector<float> q = {0.3f, -1.2f, 0.5f, 2.0f, -0.7f, 0.1f, 1.1f, -0.4f};
    const std::vector<float> k = {1.0f, 0.4f, -0.6f, 0.2f, 0.9f, -1.5f, 0.3f, 0.8f};

    auto score = [&](size_t q_pos, size_t k_pos) {
        std::vector<float> qr = q, kr = k;
        apply_rope(qr.data(), 8, q_pos, freqs.data());
        apply_rope(kr.data(), 8, k_pos, freqs.data());
        return dot(qr.data(), kr.data(), 8);
    };

    EXPECT_NEAR(score(5, 2), score(13, 10), 1e-4f);
    EXPECT_NEAR(score(7, 7), score(0, 0), 1e-4f);
    // And a different distance gives a different score.
    EXPECT_GT(std::fabs(score(5, 2) - score(5, 4)), 1e-3f);
}

}  // namespace
}  // namespace engine

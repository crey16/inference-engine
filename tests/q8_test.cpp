// Tests for 8-bit (Q8_0) and 4-bit (Q4_0) weights: the quantizers, the
// integer dot products, the linear layer, file loading, and quantized models
// checked against PyTorch.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "model.h"
#include "ops.h"
#include "test_paths.h"
#include "verify.h"
#include "weights.h"

using namespace engine;

namespace {

std::vector<BlockQ8_0> quantize(const std::vector<float>& x) {
    std::vector<BlockQ8_0> q(x.size() / kQ8Block);
    quantize_row_q8_0(x.data(), x.size(), q.data());
    return q;
}

std::vector<float> random_values(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& f : v) f = dist(rng);
    return v;
}

}  // namespace

TEST(QuantizeQ8, ScaleAndRounding) {
    // max |x| = 2.54, so d = 0.02 and each value becomes round(x / 0.02).
    std::vector<float> x(32, 0.0f);
    x[0] = 2.54f;    // -> 127
    x[1] = -2.54f;   // -> -127
    x[2] = 0.03f;    // 1.5 -> 2 (halves away from zero)
    x[3] = -0.03f;   // -1.5 -> -2
    x[4] = 0.029f;   // 1.45 -> 1
    x[5] = 1.0f;     // 50
    const std::vector<BlockQ8_0> q = quantize(x);
    ASSERT_EQ(q.size(), 1u);
    EXPECT_EQ(q[0].d, float_to_half(2.54f / 127.0f));
    EXPECT_EQ(q[0].qs[0], 127);
    EXPECT_EQ(q[0].qs[1], -127);
    EXPECT_EQ(q[0].qs[2], 2);
    EXPECT_EQ(q[0].qs[3], -2);
    EXPECT_EQ(q[0].qs[4], 1);
    EXPECT_EQ(q[0].qs[5], 50);
    EXPECT_EQ(q[0].qs[6], 0);
}

TEST(QuantizeQ8, ZeroBlockAndIndependentBlocks) {
    // Block 0 is all zeros (d = 0, no division by zero); block 1 is tiny and
    // keeps full precision even though block 2 is huge: one scale per block.
    std::vector<float> x(96, 0.0f);
    for (size_t i = 32; i < 64; ++i) x[i] = 1e-3f * (static_cast<float>(i) - 48.0f);
    for (size_t i = 64; i < 96; ++i) x[i] = 1000.0f;
    const std::vector<BlockQ8_0> q = quantize(x);
    EXPECT_EQ(q[0].d, 0);
    for (int8_t v : q[0].qs) EXPECT_EQ(v, 0);
    for (size_t i = 0; i < 32; ++i) {
        const float back = half_to_float(q[1].d) * static_cast<float>(q[1].qs[i]);
        EXPECT_NEAR(back, x[32 + i], 1.5e-3f / 127.0f * 16.0f) << i;
    }
    EXPECT_EQ(q[2].qs[0], 127);
}

TEST(QuantizeQ8, ErrorIsAtMostHalfAStep) {
    std::mt19937 rng(3);
    const std::vector<float> x = random_values(32 * 64, rng);
    const std::vector<BlockQ8_0> q = quantize(x);
    for (size_t i = 0; i < x.size(); ++i) {
        const BlockQ8_0& b = q[i / 32];
        const float d = half_to_float(b.d);
        const float back = d * static_cast<float>(b.qs[i % 32]);
        // Half a step, plus the float16 rounding of d (relative 2^-11 of 127 d).
        EXPECT_LE(std::fabs(back - x[i]), 0.5f * d + 127.0f * d * 0.0005f) << i;
    }
}

// The int8 dot product equals the exact blockwise sum (computed in double)
// to float precision, for block counts with and without an odd tail.
TEST(DotQ8, MatchesExactBlockSum) {
    std::mt19937 rng(5);
    for (size_t nb : {1u, 2u, 3u, 18u, 64u, 257u}) {
        const std::vector<BlockQ8_0> a = quantize(random_values(nb * 32, rng));
        const std::vector<BlockQ8_0> b = quantize(random_values(nb * 32, rng, 0.05f));
        double exact = 0.0, magnitude = 0.0;
        for (size_t i = 0; i < nb; ++i) {
            long s = 0;
            for (size_t k = 0; k < 32; ++k) s += a[i].qs[k] * b[i].qs[k];
            const double scale = static_cast<double>(half_to_float(a[i].d)) * half_to_float(b[i].d);
            exact += scale * static_cast<double>(s);
            magnitude += std::fabs(scale * static_cast<double>(s));
        }
        EXPECT_NEAR(dot_q8_0(a.data(), b.data(), nb), exact, 1e-6 * magnitude + 1e-12) << nb;
    }
}

// linear() with Q8_0 weights: each output is exactly dot_q8_0 of the
// quantized input row and the weight row, for any number of rows and threads,
// and block counts with and without leftovers (the main loop takes 4 blocks;
// REVIEW(q8-order) in ops.cpp).
TEST(LinearQ8, EqualsQuantizedDotExactly) {
    std::mt19937 rng(7);
    const size_t out = 13;
    for (size_t nb : {1u, 3u, 4u, 7u, 18u}) {
        const size_t in = nb * 32;
        std::vector<BlockQ8_0> w;
        for (size_t j = 0; j < out; ++j) {
            const std::vector<BlockQ8_0> row = quantize(random_values(in, rng, 0.1f));
            w.insert(w.end(), row.begin(), row.end());
        }
        for (size_t rows : {1u, 2u, 5u, 8u, 11u}) {
            Matrix x(rows, in);
            x.data = random_values(rows * in, rng);
            for (size_t threads : {1u, 3u}) {
                set_num_threads(threads);
                const Matrix y = linear(x, WeightRef(w.data()), out);
                for (size_t r = 0; r < rows; ++r) {
                    const std::vector<BlockQ8_0> xq =
                        quantize(std::vector<float>(x.row(r), x.row(r) + in));
                    for (size_t j = 0; j < out; ++j)
                        ASSERT_EQ(y.row(r)[j], dot_q8_0(xq.data(), &w[j * nb], nb))
                            << nb << " blocks, " << rows << " rows, " << threads
                            << " threads, r" << r << " j" << j;
                }
            }
        }
    }
    set_num_threads(1);
}

TEST(LinearQ8, RejectsInputsNotMultipleOf32) {
    std::vector<BlockQ8_0> w(1);
    Matrix x(1, 48);
    EXPECT_THROW(linear(x, WeightRef(w.data()), 1), std::runtime_error);
}

TEST(WeightRowQ8, Dequantizes) {
    std::mt19937 rng(9);
    const std::vector<float> values = random_values(2 * 64, rng);
    const std::vector<BlockQ8_0> q = quantize(values);  // 2 rows of 64
    std::vector<float> out(64);
    weight_row(WeightRef(q.data()), 1, 64, out.data());
    for (size_t i = 0; i < 64; ++i) {
        const BlockQ8_0& b = q[2 + i / 32];
        EXPECT_EQ(out[i], half_to_float(b.d) * static_cast<float>(b.qs[i % 32])) << i;
    }
}

TEST(TensorBytes, Q8NeedsWholeBlocks) {
    EXPECT_EQ(tensor_bytes(DType::Q8_0, {3, 64}), 3u * 2u * 34u);
    EXPECT_THROW(tensor_bytes(DType::Q8_0, {3, 48}), std::runtime_error);
    EXPECT_EQ(tensor_bytes(DType::F16, {3, 48}), 3u * 48u * 2u);
}

// A tiny model with Q8_0 weights against PyTorch computing the same function:
// dequantized weights, and each linear layer's input quantized the same way
// (tools/convert_model.py --q8).
TEST(TinyModelQ8, MatchesPyTorchReference) {
    WeightFile weights(test::source_path("tests/fixtures/tiny-q8/model.bin"));
    WeightFile reference(test::source_path("tests/fixtures/tiny-q8/reference.bin"));
    EXPECT_EQ(weights.get("model.layers.0.mlp.down_proj.weight").dtype, DType::Q8_0);
    EXPECT_EQ(weights.get("model.embed_tokens.weight").dtype, DType::Q8_0);
    EXPECT_EQ(weights.get("model.norm.weight").dtype, DType::F32);
    Model model(weights);
    const VerifyReport report = verify(model, reference, kGreedyTokens);
    ASSERT_EQ(report.prompts.size(), 3u);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
    EXPECT_LT(report.max_logit_diff, 1e-4f) << format_report(report);
}

// compare_models on known cases: a model against itself, and float32 against
// float16 weights (nearly the same function).
TEST(CompareModels, SelfAndNearlyEqual) {
    WeightFile w32(test::source_path("tests/fixtures/tiny/model.bin"));
    WeightFile w16(test::source_path("tests/fixtures/tiny-f16/model.bin"));
    const Model a(w32), b(w16);
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < 40; ++i) ids.push_back((i * 37 + 11) % 320);
    const CompareReport same = compare_models(a, a, ids);
    EXPECT_EQ(same.positions, 39u);
    EXPECT_EQ(same.mean_kl, 0.0);
    EXPECT_EQ(same.top1_agreement, 1.0);
    EXPECT_EQ(same.perplexity_a, same.perplexity_b);
    // A random 320-token model is close to uniform: perplexity of the order of 320.
    EXPECT_GT(same.perplexity_a, 30.0);
    EXPECT_LT(same.perplexity_a, 5000.0);
    const CompareReport near = compare_models(a, b, ids);
    EXPECT_GT(near.mean_kl, 0.0);
    EXPECT_LT(near.mean_kl, 1e-3);
    EXPECT_THROW(compare_models(a, b, {5}), std::runtime_error);
}

// Perplexity by hand on a 2-token sequence: exp(-log p(next)) from the logits.
TEST(CompareModels, PerplexityMatchesHandComputation) {
    WeightFile w(test::source_path("tests/fixtures/tiny/model.bin"));
    const Model m(w);
    const std::vector<int32_t> ids = {7, 42};
    const Matrix logits = m.forward(ids);
    double max = logits.row(0)[0], sum = 0.0;
    for (size_t v = 0; v < logits.cols; ++v) max = std::max(max, static_cast<double>(logits.row(0)[v]));
    for (size_t v = 0; v < logits.cols; ++v) sum += std::exp(logits.row(0)[v] - max);
    const double expected = std::exp(-(logits.row(0)[42] - max - std::log(sum)));
    EXPECT_NEAR(compare_models(m, m, ids).perplexity_a, expected, 1e-9 * expected);
}

// ---- 4-bit (Q4_0) ----

namespace {
std::vector<BlockQ4_0> quantize4(const std::vector<float>& x) {
    std::vector<BlockQ4_0> q(x.size() / kQ8Block);
    quantize_row_q4_0(x.data(), x.size(), q.data());
    return q;
}
int value4(const BlockQ4_0& b, size_t k) {
    return (k < 16 ? (b.qs[k] & 0x0F) : (b.qs[k - 16] >> 4)) - 8;
}
}  // namespace

TEST(QuantizeQ4, ScaleNibblesAndClamp) {
    // The largest magnitude is -1.6 (index 20), so d = -1.6 / -8 = 0.2 and
    // each value becomes trunc(x / 0.2 + 8.5) - 8, at most 15 - 8 = 7.
    std::vector<float> x(32, 0.0f);
    x[20] = -1.6f;  // -> -8 (stored 0, high nibble of byte 4)
    x[0] = 1.5f;    // 7.5 -> trunc(16.0) = 16: clamped to stored 15 -> 7
    x[1] = 0.3f;    // 1.5 -> trunc(10.0) = 10 -> 2
    x[2] = -0.3f;   // -1.5 -> trunc(7.0) = 7 -> -1
    x[3] = 0.59f;   // 2.95 -> trunc(11.45) = 11 -> 3
    const std::vector<BlockQ4_0> q = quantize4(x);
    EXPECT_EQ(q[0].d, float_to_half(0.2f));
    EXPECT_EQ(value4(q[0], 20), -8);
    EXPECT_EQ(q[0].qs[4] >> 4, 0);
    EXPECT_EQ(value4(q[0], 0), 7);
    EXPECT_EQ(value4(q[0], 1), 2);
    EXPECT_EQ(value4(q[0], 2), -1);
    EXPECT_EQ(value4(q[0], 3), 3);
    EXPECT_EQ(value4(q[0], 5), 0);  // zero stays zero
    const std::vector<BlockQ4_0> zero = quantize4(std::vector<float>(32, 0.0f));
    EXPECT_EQ(half_to_float(zero[0].d), 0.0f);  // -0.0 (0 / -8), as in llama.cpp
}

TEST(QuantizeQ4, ErrorIsAtMostHalfAStepExceptTheClampedTop) {
    std::mt19937 rng(13);
    const std::vector<float> x = random_values(32 * 64, rng);
    const std::vector<BlockQ4_0> q = quantize4(x);
    for (size_t i = 0; i < x.size(); ++i) {
        const BlockQ4_0& b = q[i / 32];
        const float d = std::fabs(half_to_float(b.d));
        const float back = half_to_float(b.d) * static_cast<float>(value4(b, i % 32));
        // Up to one full step where +8 had to be clamped to +7, else half a step;
        // plus the float16 rounding of d.
        EXPECT_LE(std::fabs(back - x[i]), 1.0f * d + 8.0f * d * 0.001f) << i;
    }
}

TEST(DotQ4, MatchesExactBlockSum) {
    std::mt19937 rng(17);
    for (size_t nb : {1u, 3u, 4u, 18u, 257u}) {
        const std::vector<BlockQ8_0> a = quantize(random_values(nb * 32, rng));
        const std::vector<BlockQ4_0> b = quantize4(random_values(nb * 32, rng, 0.05f));
        double exact = 0.0, magnitude = 0.0;
        for (size_t i = 0; i < nb; ++i) {
            long s = 0;
            for (size_t k = 0; k < 32; ++k) s += a[i].qs[k] * value4(b[i], k);
            const double scale = static_cast<double>(half_to_float(a[i].d)) * half_to_float(b[i].d);
            exact += scale * static_cast<double>(s);
            magnitude += std::fabs(scale * static_cast<double>(s));
        }
        EXPECT_NEAR(dot_q4_0(a.data(), b.data(), nb), exact, 1e-6 * magnitude + 1e-12) << nb;
    }
}

TEST(LinearQ4, EqualsQuantizedDotExactly) {
    std::mt19937 rng(19);
    const size_t out = 13;
    for (size_t nb : {1u, 4u, 7u, 18u}) {
        const size_t in = nb * 32;
        std::vector<BlockQ4_0> w;
        for (size_t j = 0; j < out; ++j) {
            const std::vector<BlockQ4_0> row = quantize4(random_values(in, rng, 0.1f));
            w.insert(w.end(), row.begin(), row.end());
        }
        for (size_t rows : {1u, 2u, 5u, 8u, 11u}) {
            Matrix x(rows, in);
            x.data = random_values(rows * in, rng);
            for (size_t threads : {1u, 3u}) {
                set_num_threads(threads);
                const Matrix y = linear(x, WeightRef(w.data()), out);
                for (size_t r = 0; r < rows; ++r) {
                    const std::vector<BlockQ8_0> xq = quantize(std::vector<float>(x.row(r), x.row(r) + in));
                    for (size_t j = 0; j < out; ++j)
                        ASSERT_EQ(y.row(r)[j], dot_q4_0(xq.data(), &w[j * nb], nb))
                            << nb << " blocks, " << rows << " rows, " << threads << " threads";
                }
            }
        }
    }
    set_num_threads(1);
}

TEST(WeightRowQ4, Dequantizes) {
    std::mt19937 rng(23);
    const std::vector<BlockQ4_0> q = quantize4(random_values(2 * 64, rng));
    std::vector<float> out(64);
    weight_row(WeightRef(q.data()), 1, 64, out.data());
    for (size_t i = 0; i < 64; ++i)
        EXPECT_EQ(out[i], half_to_float(q[2 + i / 32].d) * static_cast<float>(value4(q[2 + i / 32], i % 32)));
    EXPECT_EQ(tensor_bytes(DType::Q4_0, {3, 64}), 3u * 2u * 18u);
    EXPECT_THROW(tensor_bytes(DType::Q4_0, {3, 40}), std::runtime_error);
}

TEST(TinyModelQ4, MatchesPyTorchReference) {
    WeightFile weights(test::source_path("tests/fixtures/tiny-q4/model.bin"));
    WeightFile reference(test::source_path("tests/fixtures/tiny-q4/reference.bin"));
    EXPECT_EQ(weights.get("model.layers.0.mlp.down_proj.weight").dtype, DType::Q4_0);
    EXPECT_EQ(weights.get("model.embed_tokens.weight").dtype, DType::Q8_0);  // kept at 8 bits
    Model model(weights);
    const VerifyReport report = verify(model, reference, kGreedyTokens);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
    EXPECT_LT(report.max_logit_diff, 1e-4f) << format_report(report);
}

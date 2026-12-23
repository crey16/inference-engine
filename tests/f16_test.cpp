// Tests for float16 weights: conversion, the float16 dot product and linear
// layer, and a float16 model checked against PyTorch.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "model.h"
#include "ops.h"
#include "test_paths.h"
#include "verify.h"
#include "weights.h"

using namespace engine;

namespace {

uint32_t bits_of(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof b);
    return b;
}

}  // namespace

#if defined(__ARM_NEON) || defined(__aarch64__)
// On ARM the compiler has a native half type (__fp16) with hardware
// conversions: an independent reference for the software versions.
TEST(Half, ToFloatMatchesHardwareForAll65536Values) {
    for (uint32_t h = 0; h < 65536; ++h) {
        __fp16 hw;
        const uint16_t bits = static_cast<uint16_t>(h);
        std::memcpy(&hw, &bits, sizeof hw);
        const float expected = static_cast<float>(hw);
        const float ours = half_to_float(bits);
        if (std::isnan(expected)) {
            ASSERT_TRUE(std::isnan(ours)) << h;
        } else {
            ASSERT_EQ(bits_of(ours), bits_of(expected)) << "half bits " << h;
        }
    }
}

TEST(Half, FromFloatMatchesHardware) {
    std::mt19937 rng(7);
    std::vector<float> values = {0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 65519.99f, 65520.0f,
                                 1e6f, -1e6f, 6.1035156e-05f, 5.9604645e-08f, 2.9802322e-08f,
                                 2.9802326e-08f, 1e-10f, 0.1f, 1.0f / 3.0f, INFINITY, -INFINITY};
    for (int i = 0; i < 200000; ++i) {  // random bit patterns: every exponent range
        uint32_t b = rng();
        float f;
        std::memcpy(&f, &b, sizeof f);
        if (!std::isnan(f)) values.push_back(f);
    }
    for (int i = 0; i < 200000; ++i)  // and the range weights actually live in
        values.push_back(std::normal_distribution<float>(0.0f, 0.05f)(rng));
    for (float f : values) {
        const __fp16 hw = static_cast<__fp16>(f);
        uint16_t expected;
        std::memcpy(&expected, &hw, sizeof expected);
        ASSERT_EQ(float_to_half(f), expected) << "value " << f;
    }
    EXPECT_TRUE(std::isnan(half_to_float(float_to_half(NAN))));
}
#endif

TEST(Half, RoundTripsEveryHalf) {
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const float f = half_to_float(bits);
        if (std::isnan(f)) continue;
        ASSERT_EQ(float_to_half(f), bits) << h;
    }
}

TEST(Half, KnownValues) {
    EXPECT_EQ(half_to_float(0x3C00), 1.0f);
    EXPECT_EQ(half_to_float(0xC000), -2.0f);
    EXPECT_EQ(half_to_float(0x7BFF), 65504.0f);         // largest half
    EXPECT_EQ(half_to_float(0x0001), 5.9604645e-08f);   // smallest subnormal
    EXPECT_EQ(float_to_half(1.0f + 1.0f / 2048.0f), 0x3C00);  // tie: rounds to even (down)
    EXPECT_EQ(float_to_half(1.0f + 3.0f / 2048.0f), 0x3C02);  // tie: rounds to even (up)
}

// The float16 dot product equals the float32 one on the same (converted)
// values, for every length (tail loop included).
TEST(DotF16, MatchesFloat32OnConvertedValues) {
    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t n = 0; n < 70; ++n) {
        std::vector<float> a(n), b32(n);
        std::vector<uint16_t> b16(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b16[i] = float_to_half(dist(rng));
            b32[i] = half_to_float(b16[i]);
        }
        // Same values, same order of operations: identical results.
        EXPECT_EQ(dot_f16(a.data(), b16.data(), n), dot(a.data(), b32.data(), n)) << n;
    }
}

TEST(LinearF16, MatchesFloat32OnConvertedWeights) {
    std::mt19937 rng(5);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const size_t rows = 3, in = 37, out = 11;
    Matrix x(rows, in);
    for (float& v : x.data) v = dist(rng);
    std::vector<uint16_t> w16(out * in);
    std::vector<float> w32(out * in);
    for (size_t i = 0; i < w16.size(); ++i) {
        w16[i] = float_to_half(dist(rng));
        w32[i] = half_to_float(w16[i]);
    }
    for (size_t threads : {1u, 4u}) {
        set_num_threads(threads);
        const Matrix a = linear(x, WeightRef(w16.data()), out);
        const Matrix b = linear(x, WeightRef(w32.data()), out);
        EXPECT_EQ(a.data, b.data) << threads << " threads";
    }
    set_num_threads(1);
    float row[37];
    weight_row(WeightRef(w16.data()), 2, in, row);
    for (size_t i = 0; i < in; ++i) EXPECT_EQ(row[i], w32[2 * in + i]);
}

// The tiny model converted to float16 (tools/convert_model.py) matches
// PyTorch running the same rounded weights in float32.
TEST(TinyModelF16, MatchesPyTorchReference) {
    WeightFile weights(test::source_path("tests/fixtures/tiny-f16/model.bin"));
    WeightFile reference(test::source_path("tests/fixtures/tiny-f16/reference.bin"));
    EXPECT_EQ(weights.get("model.layers.0.self_attn.q_proj.weight").dtype, DType::F16);
    EXPECT_EQ(weights.get("model.norm.weight").dtype, DType::F32);  // norms stay float32
    Model model(weights);
    const VerifyReport report = verify(model, reference, kGreedyTokens);
    ASSERT_EQ(report.prompts.size(), 3u);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
    EXPECT_LT(report.max_logit_diff, 1e-4f) << format_report(report);
}

// The tiled linear() gives every output exactly dot()'s result, for float32
// and float16 weights, odd sizes (tile and chunk edges, input tails) and any
// thread count. This is what keeps prefill and decode bit-identical.
TEST(LinearTiles, EveryOutputEqualsDotExactly) {
    std::mt19937 rng(11);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t rows : {1u, 2u, 3u, 5u, 8u}) {
        for (size_t in : {3u, 16u, 37u, 64u, 100u}) {
            const size_t out = 7;
            Matrix x(rows, in);
            for (float& v : x.data) v = dist(rng);
            std::vector<float> w32(out * in);
            std::vector<uint16_t> w16(out * in);
            for (size_t i = 0; i < w32.size(); ++i) {
                w16[i] = float_to_half(dist(rng));
                w32[i] = half_to_float(w16[i]);
            }
            for (size_t threads : {1u, 3u}) {
                set_num_threads(threads);
                const Matrix y32 = linear(x, WeightRef(w32.data()), out);
                const Matrix y16 = linear(x, WeightRef(w16.data()), out);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < out; ++j) {
                        const float expected = dot(x.row(r), w32.data() + j * in, in);
                        ASSERT_EQ(y32.row(r)[j], expected) << rows << "x" << in << " r" << r << " j" << j;
                        ASSERT_EQ(y16.row(r)[j], expected) << rows << "x" << in << " r" << r << " j" << j;
                    }
            }
        }
    }
    set_num_threads(1);
}

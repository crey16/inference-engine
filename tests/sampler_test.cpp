// Tests for temperature, top-k and top-p sampling.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sampler.h"

namespace engine {
namespace {

constexpr float kTol = 1e-5f;

// Logits whose softmax is exactly `probs` (log of each probability).
std::vector<float> logits_for(const std::vector<float>& probs) {
    std::vector<float> l;
    for (float p : probs) l.push_back(std::log(p));
    return l;
}

SamplerConfig cfg(float temperature, size_t top_k = 0, float top_p = 1.0f, uint64_t seed = 0) {
    SamplerConfig c;
    c.temperature = temperature;
    c.top_k = top_k;
    c.top_p = top_p;
    c.seed = seed;
    return c;
}

void expect_distribution(const std::vector<Candidate>& got,
                         const std::vector<Candidate>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        EXPECT_EQ(got[i].id, want[i].id) << "rank " << i;
        EXPECT_NEAR(got[i].prob, want[i].prob, kTol) << "rank " << i;
    }
}

TEST(Argmax, FirstOnTies) {
    const float x[] = {1, 3, 3, 2};
    EXPECT_EQ(argmax(x, 4), 1);
}

TEST(Sampler, TemperatureZeroIsGreedy) {
    const std::vector<float> l = {0.1f, 2.0f, 1.5f};
    Sampler s(cfg(0.0f));
    expect_distribution(s.distribution(l.data(), l.size()), {{1, 1.0f}});
    for (int i = 0; i < 10; ++i) EXPECT_EQ(s.sample(l.data(), l.size()), 1);
}

TEST(Sampler, TemperatureOneIsPlainSoftmax) {
    const auto l = logits_for({0.1f, 0.2f, 0.7f});
    Sampler s(cfg(1.0f));
    expect_distribution(s.distribution(l.data(), l.size()), {{2, 0.7f}, {1, 0.2f}, {0, 0.1f}});
}

TEST(Sampler, TemperatureSharpensOrFlattens) {
    // Logits 0 and ln 2: at T = 1 the odds are 1:2.
    const std::vector<float> l = {0.0f, std::log(2.0f)};
    // T = 0.5 doubles the logits: odds 1:4.
    expect_distribution(Sampler(cfg(0.5f)).distribution(l.data(), 2), {{1, 0.8f}, {0, 0.2f}});
    // T = 2 halves them: odds 1:sqrt(2).
    const float r = std::sqrt(2.0f);
    expect_distribution(Sampler(cfg(2.0f)).distribution(l.data(), 2),
                        {{1, r / (1 + r)}, {0, 1 / (1 + r)}});
}

TEST(Sampler, LargeLogitsDoNotOverflow) {
    const std::vector<float> l = {1000.0f, 1001.0f};
    expect_distribution(Sampler(cfg(1.0f)).distribution(l.data(), 2),
                        {{1, 0.7310586f}, {0, 0.2689414f}});
}

TEST(Sampler, TopKKeepsKBestAndRenormalizes) {
    const auto l = logits_for({0.1f, 0.4f, 0.2f, 0.3f});
    expect_distribution(Sampler(cfg(1.0f, 2)).distribution(l.data(), 4),
                        {{1, 0.4f / 0.7f}, {3, 0.3f / 0.7f}});
    // k larger than the vocabulary means no limit.
    EXPECT_EQ(Sampler(cfg(1.0f, 100)).distribution(l.data(), 4).size(), 4u);
}

TEST(Sampler, TopPKeepsSmallestSetReachingP) {
    const auto l = logits_for({0.5f, 0.3f, 0.15f, 0.05f});
    // 0.5 < 0.75, 0.5 + 0.3 = 0.8 >= 0.75: keep two.
    expect_distribution(Sampler(cfg(1.0f, 0, 0.75f)).distribution(l.data(), 4),
                        {{0, 0.625f}, {1, 0.375f}});
    // 0.8 < 0.9, 0.95 >= 0.9: keep three.
    EXPECT_EQ(Sampler(cfg(1.0f, 0, 0.9f)).distribution(l.data(), 4).size(), 3u);
    // Tiny p: the top token alone always survives.
    expect_distribution(Sampler(cfg(1.0f, 0, 0.01f)).distribution(l.data(), 4), {{0, 1.0f}});
}

TEST(Sampler, TopKIsAppliedBeforeTopP) {
    const auto l = logits_for({0.5f, 0.3f, 0.15f, 0.05f});
    // After top-k = 3 and renormalizing: 0.526, 0.316, 0.158. Cumulative 0.842
    // reaches 0.8 at the second token.
    expect_distribution(Sampler(cfg(1.0f, 3, 0.8f)).distribution(l.data(), 4),
                        {{0, 0.625f}, {1, 0.375f}});
}

// REVIEW(statistical-test): Sampling is random, so this test checks
// frequencies over many draws. The seed is fixed, so the draws are the same
// every run: the test cannot fail by bad luck, yet it would fail if the
// sampler favoured the wrong tokens. 200,000 draws put the expected error
// around 0.001, well inside the 0.005 tolerance.
TEST(Sampler, FrequenciesMatchProbabilities) {
    const auto l = logits_for({0.1f, 0.2f, 0.7f});
    Sampler s(cfg(1.0f, 0, 1.0f, /*seed=*/42));
    const int n = 200000;
    std::vector<int> counts(3, 0);
    for (int i = 0; i < n; ++i) ++counts[static_cast<size_t>(s.sample(l.data(), 3))];
    EXPECT_NEAR(counts[0] / double(n), 0.1, 0.005);
    EXPECT_NEAR(counts[1] / double(n), 0.2, 0.005);
    EXPECT_NEAR(counts[2] / double(n), 0.7, 0.005);
}

TEST(Sampler, NeverPicksFilteredTokens) {
    const auto l = logits_for({0.1f, 0.4f, 0.2f, 0.3f});
    Sampler s(cfg(1.5f, 2, 1.0f, 7));
    for (int i = 0; i < 10000; ++i) {
        const int32_t id = s.sample(l.data(), 4);
        ASSERT_TRUE(id == 1 || id == 3) << "picked " << id;
    }
}

TEST(Sampler, SameSeedSameSequence) {
    const auto l = logits_for({0.25f, 0.25f, 0.25f, 0.25f});
    Sampler a(cfg(1.0f, 0, 1.0f, 123)), b(cfg(1.0f, 0, 1.0f, 123)), c(cfg(1.0f, 0, 1.0f, 124));
    std::vector<int32_t> sa, sb, sc;
    for (int i = 0; i < 50; ++i) {
        sa.push_back(a.sample(l.data(), 4));
        sb.push_back(b.sample(l.data(), 4));
        sc.push_back(c.sample(l.data(), 4));
    }
    EXPECT_EQ(sa, sb);
    EXPECT_NE(sa, sc);
}

TEST(Sampler, RejectsBadSettings) {
    EXPECT_THROW(Sampler(cfg(-1.0f)), std::runtime_error);
    EXPECT_THROW(Sampler(cfg(1.0f, 0, 0.0f)), std::runtime_error);
    EXPECT_THROW(Sampler(cfg(1.0f, 0, 1.5f)), std::runtime_error);
    EXPECT_THROW(Sampler(cfg(std::nanf(""))), std::runtime_error);
    Sampler s(cfg(1.0f));
    EXPECT_THROW(s.distribution(nullptr, 0), std::runtime_error);
}

}  // namespace
}  // namespace engine

// End-to-end tests of the forward pass on the tiny random model.
#include <gtest/gtest.h>

#include <cmath>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "model.h"
#include "ops.h"
#include "test_paths.h"
#include "verify.h"
#include "weights.h"

namespace engine {
namespace {

// REVIEW(fixture): A test fixture is a class whose members every TEST_F in
// the group can use. SetUpTestSuite runs once for the whole group, so the
// files are loaded once rather than in every test.
class TinyModel : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        weights_ = new WeightFile(test::kTinyModel);
        reference_ = new WeightFile(test::kTinyReference);
        model_ = new Model(*weights_);
    }
    static void TearDownTestSuite() {
        delete model_;       // the model points into weights_, so delete it first
        delete reference_;
        delete weights_;
    }

    // Token ids of the reference's longest prompt (17 tokens).
    static std::vector<int32_t> long_prompt() {
        const TensorView& t = reference_->get("prompt2/input_ids");
        return std::vector<int32_t>(t.i32(), t.i32() + t.num_elements());
    }

    static WeightFile* weights_;
    static WeightFile* reference_;
    static Model* model_;
};

WeightFile* TinyModel::weights_ = nullptr;
WeightFile* TinyModel::reference_ = nullptr;
Model* TinyModel::model_ = nullptr;

TEST_F(TinyModel, MatchesPyTorchReference) {
    const VerifyReport report = verify(*model_, *reference_, kGreedyTokens);
    ASSERT_EQ(report.prompts.size(), 3u);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
    // The tiny model currently agrees to about 3e-6. A much tighter bound than
    // the pass tolerance catches small regressions the pass check would miss.
    EXPECT_LT(report.max_logit_diff, 1e-4f) << format_report(report);
    for (const PromptReport& p : report.prompts)
        for (float d : p.hidden_diffs) EXPECT_LT(d, 1e-4f);
}

// REVIEW(causal-test): With a causal mask, the result at position t depends
// only on tokens 0..t. So running a prefix of the prompt must give the same
// rows as running the whole prompt. The KV cache relies on exactly this: it
// keeps earlier positions' work instead of recomputing it.
TEST_F(TinyModel, EarlierPositionsIgnoreLaterTokens) {
    const std::vector<int32_t> full = long_prompt();
    const std::vector<int32_t> prefix(full.begin(), full.begin() + 10);

    const Matrix all = model_->forward(full);
    const Matrix part = model_->forward(prefix);
    ASSERT_EQ(part.rows, 10u);
    for (size_t t = 0; t < part.rows; ++t)
        for (size_t j = 0; j < part.cols; ++j)
            ASSERT_NEAR(part.row(t)[j], all.row(t)[j], 1e-5f) << "position " << t;
}

TEST_F(TinyModel, LastOnlyEqualsLastRow) {
    const std::vector<int32_t> ids = long_prompt();
    const Matrix all = model_->forward(ids);
    const Matrix last = model_->forward(ids, /*last_only=*/true);
    ASSERT_EQ(last.rows, 1u);
    ASSERT_EQ(last.cols, all.cols);
    for (size_t j = 0; j < last.cols; ++j)
        EXPECT_NEAR(last.row(0)[j], all.row(all.rows - 1)[j], 1e-5f);
}

TEST_F(TinyModel, GenerateKeepsPromptAndAppendsTokens) {
    const std::vector<int32_t> ids = {5, 17, 42};
    const std::vector<int32_t> out = model_->generate_greedy(ids, 4);
    ASSERT_EQ(out.size(), 7u);
    for (size_t i = 0; i < ids.size(); ++i) EXPECT_EQ(out[i], ids[i]);
    for (int32_t id : out) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, 320);
    }
}

TEST_F(TinyModel, CallbackSeesEachTokenAndCanStop) {
    const std::vector<int32_t> ids = {5, 17, 42};
    const std::vector<int32_t> full = model_->generate_greedy(ids, 4);
    std::vector<int32_t> seen;
    const std::vector<int32_t> stopped = model_->generate_greedy(ids, 4, [&](int32_t id) {
        seen.push_back(id);
        return seen.size() < 2;  // stop after the second token
    });
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(stopped.size(), ids.size() + 2);
    EXPECT_EQ(seen[0], full[3]);
    EXPECT_EQ(seen[1], full[4]);
}

TEST_F(TinyModel, SamplingIsReproducibleWithASeed) {
    const std::vector<int32_t> ids = {5, 17, 42};
    SamplerConfig c;
    c.temperature = 1.0f;
    c.top_p = 0.9f;
    c.seed = 99;
    Sampler a(c), b(c);
    EXPECT_EQ(model_->generate(ids, 6, a), model_->generate(ids, 6, b));
}

TEST_F(TinyModel, TemperatureZeroMatchesGreedy) {
    const std::vector<int32_t> ids = {5, 17, 42};
    Sampler greedy(SamplerConfig{});
    EXPECT_EQ(model_->generate(ids, 5, greedy), model_->generate_greedy(ids, 5));
}

// REVIEW(cache-tests): The cache is an optimization, so the test is simple:
// it must not change any result. Feeding the prompt in pieces, or one token at
// a time, must give the same logits as feeding it whole, and cached generation
// must produce the same tokens as uncached.
TEST_F(TinyModel, CacheInPiecesMatchesWholeSequence) {
    const std::vector<int32_t> ids = long_prompt();  // 17 tokens
    const Matrix whole = model_->forward(ids);

    for (size_t chunk : {1u, 3u, 7u, 17u}) {
        KVCache cache(model_->config(), ids.size());
        size_t row = 0;
        for (size_t start = 0; start < ids.size(); start += chunk) {
            const size_t end = std::min(ids.size(), start + chunk);
            const Matrix part = model_->forward(
                std::vector<int32_t>(ids.begin() + start, ids.begin() + end), cache);
            ASSERT_EQ(part.rows, end - start);
            for (size_t t = 0; t < part.rows; ++t, ++row)
                for (size_t j = 0; j < part.cols; ++j)
                    // Exact: every output is summed in the same order whatever
                    // the batch size (see REVIEW(same-order) in ops.cpp).
                    ASSERT_EQ(part.row(t)[j], whole.row(row)[j])
                        << "chunk " << chunk << ", position " << row;
        }
        EXPECT_EQ(cache.size(), ids.size());
    }
}

TEST_F(TinyModel, CachedGenerationMatchesUncached) {
    const std::vector<int32_t> ids = long_prompt();
    Sampler a(SamplerConfig{}), b(SamplerConfig{});
    EXPECT_EQ(model_->generate(ids, 20, a, nullptr, /*use_cache=*/true),
              model_->generate(ids, 20, b, nullptr, /*use_cache=*/false));

    SamplerConfig c;
    c.temperature = 1.0f;
    c.seed = 5;
    Sampler s1(c), s2(c);
    EXPECT_EQ(model_->generate(ids, 20, s1, nullptr, true),
              model_->generate(ids, 20, s2, nullptr, false));
}

TEST_F(TinyModel, CacheCapacityAndClear) {
    KVCache cache(model_->config(), 4);
    model_->forward({1, 2, 3}, cache);
    EXPECT_EQ(cache.size(), 3u);
    EXPECT_THROW(model_->forward({4, 5}, cache), std::runtime_error);  // 5 > 4
    EXPECT_EQ(cache.size(), 3u);  // a failed call leaves the cache as it was
    cache.clear();
    EXPECT_EQ(cache.size(), 0u);
    // After clear, the same tokens give the same result as a fresh cache.
    const Matrix again = model_->forward({1, 2, 3}, cache, true);
    const Matrix fresh = model_->forward({1, 2, 3}, true);
    for (size_t j = 0; j < fresh.cols; ++j) EXPECT_FLOAT_EQ(again.row(0)[j], fresh.row(0)[j]);
}

TEST_F(TinyModel, ThreadedForwardIsIdentical) {
    const std::vector<int32_t> ids = long_prompt();
    set_num_threads(1);
    const Matrix one = model_->forward(ids);
    const std::vector<int32_t> gen_one = model_->generate_greedy(ids, 10);
    set_num_threads(4);
    const Matrix four = model_->forward(ids);
    const std::vector<int32_t> gen_four = model_->generate_greedy(ids, 10);
    set_num_threads(1);
    EXPECT_EQ(four.data, one.data);  // bit-identical, see ParallelLinear test
    EXPECT_EQ(gen_four, gen_one);
}

TEST_F(TinyModel, RejectsBadInput) {
    EXPECT_THROW(model_->forward({}), std::runtime_error);
    EXPECT_THROW(model_->forward({1, 2, 320}), std::runtime_error);  // vocab is 0..319
    EXPECT_THROW(model_->forward({-1}), std::runtime_error);
}

TEST(MaxAbsDiff, FindsTheLargestAndNeverMissesNaN) {
    const std::vector<float> a = {1.0f, -2.0f, 3.0f, 4.0f};
    EXPECT_EQ(max_abs_diff(a.data(), std::vector<float>{1.0f, 1.0f, 3.5f, 4.0f}.data(), 4), 3.0f);
    for (size_t at = 0; at < a.size(); ++at) {  // first, middle or last
        std::vector<float> b = {1.0f, 1.0f, 3.5f, 4.0f};
        b[at] = std::nanf("");
        EXPECT_TRUE(std::isnan(max_abs_diff(a.data(), b.data(), 4))) << at;
        EXPECT_TRUE(std::isnan(max_abs_diff(b.data(), a.data(), 4))) << at;
    }
}

}  // namespace
}  // namespace engine

// Runs `verify` on the real SmolLM2-135M. Takes about 15 seconds, so it is a
// separate program labelled "slow" (skip it with: ctest -LE slow).
// The model is not in git; create it with tools/export_weights.py.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>

#include "engine.h"
#include "model.h"
#include "test_paths.h"
#include "verify.h"
#include "weights.h"

namespace engine {
namespace {

TEST(SmolLM2_135M, MatchesPyTorchReference) {
    const std::string model_path = test::source_path("models/smollm2-135m/model.bin");
    const std::string ref_path = test::source_path("models/smollm2-135m/reference.bin");
    if (!std::filesystem::exists(model_path) || !std::filesystem::exists(ref_path))
        GTEST_SKIP() << "models/smollm2-135m not exported; see tools/export_weights.py";

    WeightFile weights(model_path);
    WeightFile reference(ref_path);
    Model model(weights);
    const VerifyReport report = verify(model, reference, kGreedyTokens);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
}

// The library API on the real model: greedy tokens equal PyTorch's, and text
// streams correctly on a prompt that invites multi-byte characters.
TEST(SmolLM2_135M, EngineApiMatchesPyTorchGreedy) {
    const std::string dir = test::source_path("models/smollm2-135m");
    if (!std::filesystem::exists(dir + "/model.bin") || !std::filesystem::exists(dir + "/tokenizer.bin"))
        GTEST_SKIP() << "models/smollm2-135m not exported; see tools/export_weights.py";

    const Engine eng(dir);
    WeightFile reference(dir + "/reference.bin");
    for (size_t i = 0; reference.contains("prompt" + std::to_string(i) + "/input_ids"); ++i) {
        const std::string p = "prompt" + std::to_string(i) + "/";
        const TensorView& in = reference.get(p + "input_ids");
        const TensorView& greedy = reference.get(p + "greedy_ids");
        GenerateRequest req;
        req.prompt_ids.assign(in.i32(), in.i32() + in.num_elements());
        req.max_tokens = std::min<size_t>(kGreedyTokens, greedy.num_elements() - in.num_elements());
        req.stop_at_eos = false;
        const GenerateResult r = eng.generate(req);
        ASSERT_EQ(r.ids.size(), req.max_tokens);
        for (size_t j = 0; j < r.ids.size(); ++j)
            EXPECT_EQ(r.ids[j], greedy.i32()[in.num_elements() + j]) << "prompt " << i << " token " << j;
    }

    GenerateRequest req;
    req.prompt = "Here are some emoji and accented words: \xF0\x9F\x98\x80 caf\xC3\xA9,";
    req.max_tokens = 40;
    req.sampling.temperature = 0.9f;
    req.sampling.seed = 11;
    std::string streamed;
    req.on_text = [&](const std::string& piece) { streamed += piece; return true; };
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(r.prompt_ids, eng.tokenizer().encode(req.prompt));
    EXPECT_EQ(streamed, r.text);
    EXPECT_FALSE(r.text.empty());
}

}  // namespace
}  // namespace engine

// Runs `verify` on the real SmolLM2-135M. Takes about 15 seconds, so it is a
// separate program labelled "slow" (skip it with: ctest -LE slow).
// The model is not in git; create it with tools/export_weights.py.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

#include "engine.h"
#include "model.h"
#include "test_paths.h"
#include "tokenizer.h"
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
    Model model(weights, test::backend());
    const VerifyReport report = verify(model, reference, kGreedyTokens);
    EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
}

// SmolLM2-1.7B-Instruct, the model for chat use: same check as above
// (about 10 seconds; skipped if not exported).
TEST(SmolLM2_1_7B_Instruct, MatchesPyTorchReference) {
    const std::string dir = test::source_path("models/smollm2-1.7b-instruct");
    if (!std::filesystem::exists(dir + "/model.bin") || !std::filesystem::exists(dir + "/reference.bin"))
        GTEST_SKIP() << "models/smollm2-1.7b-instruct not exported; see tools/export_weights.py";
    // On the GPU the float32 model does not fit (6.85 GB of weights, 8 GB card):
    // the check against PyTorch is then Float16Models', and the chat uses it too.
    if (!test::on_gpu()) {
        WeightFile weights(dir + "/model.bin");
        WeightFile reference(dir + "/reference.bin");
        Model model(weights);
        const VerifyReport report = verify(model, reference, kGreedyTokens);
        EXPECT_TRUE(report.passed(kLogitTolerance)) << format_report(report);
    } else if (!std::filesystem::exists(dir + "-f16/model.bin")) {
        GTEST_SKIP() << "the GPU needs the float16 model; see tools/convert_model.py";
    }

    // The chat format end to end: the reply ends at <|im_end|>.
    const Engine eng(test::on_gpu() ? dir + "-f16" : dir, test::backend());
    GenerateRequest req;
    req.messages = {{"user", "What is the capital of France? Answer in one word."}};
    req.max_tokens = 20;
    const GenerateResult r = eng.generate(req);
    EXPECT_EQ(r.finish, FinishReason::EndOfText);
    EXPECT_NE(r.text.find("Paris"), std::string::npos) << r.text;
}

// The float16 conversions (tools/convert_model.py), each against PyTorch
// running the same rounded weights. Skipped for any that are not converted.
TEST(Float16Models, MatchPyTorchReference) {
    size_t checked = 0;
    for (const char* name : {"models/smollm2-135m-f16", "models/smollm2-1.7b-instruct-f16"}) {
        const std::string dir = test::source_path(name);
        if (!std::filesystem::exists(dir + "/model.bin")) continue;
        WeightFile weights(dir + "/model.bin");
        WeightFile reference(dir + "/reference.bin");
        EXPECT_EQ(weights.get("model.embed_tokens.weight").dtype, DType::F16) << name;
        Model model(weights, test::backend());
        const VerifyReport report = verify(model, reference, kGreedyTokens);
        EXPECT_TRUE(report.passed(kLogitTolerance)) << name << "\n" << format_report(report);
        ++checked;
    }
    if (checked == 0) GTEST_SKIP() << "no float16 models; see tools/convert_model.py";
}

// Real 8-bit models are NOT compared logit by logit with PyTorch: rounding
// inputs to 8 bits is a step function, so a 1e-7 float difference can move a
// value to the next step, and layer 1 alone then differs by ~0.04 (measured,
// docs/int8.md). The tiny model checks the arithmetic exactly; here the
// quality against float32 is checked, as quantization is usually evaluated.
// Measured 2026-12-23: 135M KL 0.0050, top-1 98.0%, perplexity +0.8%;
// 1.7B KL 0.0021, top-1 97.4%, -0.03% (PyTorch on the same Q8_0 function:
// KL 0.0050 / 0.0021, top-1 97.1% / 97.2%).
TEST(Q8Models, QualityCloseToFloat32) {
    if (test::on_gpu()) GTEST_SKIP() << "the CUDA backend has no 8-bit kernels";
    size_t checked = 0;
    for (const char* name : {"models/smollm2-135m", "models/smollm2-1.7b-instruct"}) {
        const std::string f32 = test::source_path(name);
        const std::string q8 = f32 + "-q8";
        if (!std::filesystem::exists(q8 + "/model.bin") || !std::filesystem::exists(f32 + "/model.bin"))
            continue;
        WeightFile wa(f32 + "/model.bin"), wb(q8 + "/model.bin");
        EXPECT_EQ(wb.get("model.embed_tokens.weight").dtype, DType::Q8_0) << name;
        const Model a(wa), b(wb);
        std::ifstream in(test::source_path("tests/fixtures/eval-text.txt"));
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const Tokenizer tok(f32 + "/tokenizer.bin");
        const CompareReport r = compare_models(a, b, tok.encode(text));
        EXPECT_GT(r.positions, 600u);
        EXPECT_LT(r.mean_kl, 0.01) << name;
        EXPECT_GT(r.top1_agreement, 0.95) << name;
        EXPECT_LT(r.perplexity_b / r.perplexity_a, 1.02) << name;
        ++checked;
    }
    if (checked == 0) GTEST_SKIP() << "no Q8_0 models; see tools/convert_model.py --q8";
}

// The library API on the real model: greedy tokens equal PyTorch's, and text
// streams correctly on a prompt that invites multi-byte characters.
TEST(SmolLM2_135M, EngineApiMatchesPyTorchGreedy) {
    const std::string dir = test::source_path("models/smollm2-135m");
    if (!std::filesystem::exists(dir + "/model.bin") || !std::filesystem::exists(dir + "/tokenizer.bin"))
        GTEST_SKIP() << "models/smollm2-135m not exported; see tools/export_weights.py";

    const Engine eng(dir, test::backend());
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

std::string from_hex(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2)
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    return out;
}

// Constrained output on the real model, with text prompts and text choices
// going through the C++ tokenizer, equals Hugging Face's constrained greedy
// output (tools/make_constraint_reference.py).
TEST(SmolLM2_135M, ConstrainedOutputMatchesHuggingFace) {
    const std::string dir = test::source_path("models/smollm2-135m");
    if (!std::filesystem::exists(dir + "/model.bin"))
        GTEST_SKIP() << "models/smollm2-135m not exported; see tools/export_weights.py";
    const Engine eng(dir, test::backend());
    std::ifstream in(test::source_path("tests/fixtures/smollm2-135m-constraint.tsv"));
    ASSERT_TRUE(in);
    std::string line;
    size_t cases = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::istringstream fields(line);
        for (std::string part; std::getline(fields, part, '\t');) f.push_back(part);
        ASSERT_EQ(f.size(), 4u);
        GenerateRequest req;
        req.prompt = from_hex(f[0]);
        std::istringstream choices(f[1]);
        for (std::string c; std::getline(choices, c, ',');) req.choices.push_back(from_hex(c));
        std::vector<int32_t> expected;
        std::istringstream ids(f[2]);
        for (int32_t id; ids >> id;) expected.push_back(id);
        const int index = std::stoi(f[3]);

        const GenerateResult r = eng.generate(req);
        EXPECT_EQ(r.ids, expected) << req.prompt;
        EXPECT_EQ(r.choice, index) << req.prompt;
        EXPECT_EQ(r.text, req.choices[static_cast<size_t>(index)]) << req.prompt;
        ++cases;
    }
    EXPECT_EQ(cases, 10u);
}

}  // namespace
}  // namespace engine

// Runs `verify` on the real SmolLM2-135M. Takes about 15 seconds, so it is a
// separate program labelled "slow" (skip it with: ctest -LE slow).
// The model is not in git; create it with tools/export_weights.py.
#include <gtest/gtest.h>

#include <filesystem>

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

}  // namespace
}  // namespace engine

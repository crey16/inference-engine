// Tests for the weight-file loader, using the tiny fixture.
#include <gtest/gtest.h>

#include <stdexcept>

#include "test_paths.h"
#include "weights.h"

namespace engine {
namespace {

using test::kTinyModel;
using test::kTinyReference;

TEST(WeightFile, ReadsConfigOfTinyModel) {
    // These values are set in tools/make_test_fixture.py.
    WeightFile file(kTinyModel);
    ASSERT_TRUE(file.has_config());
    const ModelConfig& c = file.config();
    EXPECT_EQ(c.vocab_size, 320u);
    EXPECT_EQ(c.hidden_size, 48u);
    EXPECT_EQ(c.n_layers, 3u);
    EXPECT_EQ(c.n_heads, 6u);
    EXPECT_EQ(c.n_kv_heads, 2u);
    EXPECT_EQ(c.intermediate_size, 112u);
    EXPECT_EQ(c.tie_word_embeddings, 1u);
}

TEST(WeightFile, TensorShapeAndDtype) {
    WeightFile file(kTinyReference);
    const TensorView& ids = file.get("prompt0/input_ids");
    EXPECT_EQ(ids.dtype, DType::I32);
    EXPECT_EQ(ids.num_elements(), 1u);  // the fixture's first prompt is 1 token
    // Asking for the wrong type is an error, not a silent reinterpretation.
    EXPECT_THROW(ids.f32(), std::runtime_error);
}

// REVIEW(error-tests): Testing the failure paths matters as much as the happy
// path. EXPECT_THROW checks that bad input raises an error instead of reading
// garbage memory, which in C++ would often "work" and give wrong numbers.
TEST(WeightFile, MissingTensorThrows) {
    WeightFile file(kTinyModel);
    EXPECT_FALSE(file.contains("no/such/tensor"));
    EXPECT_THROW(file.get("no/such/tensor"), std::runtime_error);
}

TEST(WeightFile, MissingFileThrows) {
    EXPECT_THROW(WeightFile("/nonexistent/model.bin"), std::runtime_error);
}

TEST(WeightFile, NonWeightFileThrows) {
    // Any file without the "IENG" magic bytes is rejected.
    EXPECT_THROW(WeightFile(test::source_path("CMakeLists.txt")), std::runtime_error);
}

}  // namespace
}  // namespace engine

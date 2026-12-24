// Compares the engine's output with the reference outputs in reference.bin.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "model.h"
#include "weights.h"

namespace engine {

// Largest logit difference we accept. Our sums run in a different order from
// PyTorch's, so float rounding differs slightly; real bugs are far larger.
// Shared by `engine verify` and the tests so they can never disagree.
constexpr float kLogitTolerance = 1e-2f;
// Generated tokens compared per prompt (the reference has 32).
constexpr size_t kGreedyTokens = 32;

// The largest |a[i] - b[i]|, or NaN if any difference is NaN.
//
// REVIEW(nan-compare): Every comparison with NaN is false, so the usual
// "if (d > worst) worst = d" silently skips NaN, and a loop that does store one
// can overwrite it with the next ordinary value. A check that must not miss
// NaN has to stop at the first one.
float max_abs_diff(const float* a, const float* b, size_t n);

struct PromptReport {
    size_t n_tokens = 0;
    float max_logit_diff = 0.0f;      // largest |ours - reference| over all logits
    size_t argmax_mismatches = 0;     // positions whose top token differs
    size_t greedy_checked = 0;        // generated tokens compared
    size_t greedy_matched = 0;        // ...and how many agreed, from the start
    std::vector<float> hidden_diffs;  // per layer; filled only where reference has them
};

struct VerifyReport {
    std::vector<PromptReport> prompts;
    float max_logit_diff = 0.0f;
    bool passed(float logit_tolerance) const;
};

// `greedy_tokens` caps how many generated tokens are checked per prompt
// (generation without a KV cache is slow).
VerifyReport verify(const Model& model, const WeightFile& reference, size_t greedy_tokens);

std::string format_report(const VerifyReport& report);

// REVIEW(quantization-quality): Compares two versions of the same model (for
// example float32 and 8-bit) on one token sequence, the way quantization is
// usually evaluated: at each position, the KL divergence between the two
// next-token distributions (how much probability moved), whether the top
// token agrees, and each model's perplexity on the text (exp of the average
// negative log-probability of the true next token; lower is better).
struct CompareReport {
    size_t positions = 0;
    double perplexity_a = 0.0;
    double perplexity_b = 0.0;
    double mean_kl = 0.0;      // KL(a || b), in nats, averaged over positions
    double max_kl = 0.0;
    double top1_agreement = 0.0;  // fraction of positions with the same top token
};
CompareReport compare_models(const Model& a, const Model& b, const std::vector<int32_t>& ids);

}  // namespace engine

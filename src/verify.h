// Compares the engine's output with the reference outputs in reference.bin.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "model.h"
#include "weights.h"

namespace engine {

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

}  // namespace engine

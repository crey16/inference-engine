// Chooses the next token from the model's logits: greedy, or random with
// temperature, top-k and top-p (nucleus) filtering.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace engine {

struct SamplerConfig {
    float temperature = 0.0f;  // 0 = greedy (always the top token)
    size_t top_k = 0;          // keep only the k most likely tokens; 0 = no limit
    float top_p = 1.0f;        // keep the smallest set with total probability >= p; 1 = no limit
    uint64_t seed = 0;
};

struct Candidate {
    int32_t id;
    float prob;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& config);  // throws on invalid settings

    // The tokens that can still be chosen after temperature, top-k and top-p,
    // most likely first, with probabilities summing to 1. Exposed for testing.
    std::vector<Candidate> distribution(const float* logits, size_t n) const;

    // Picks the next token. Greedy if temperature is 0; otherwise random.
    int32_t sample(const float* logits, size_t n);

    const SamplerConfig& config() const { return config_; }

private:
    double uniform();  // in [0, 1)

    SamplerConfig config_;
    std::mt19937_64 rng_;
};

// Index of the largest value; the first one on ties.
int32_t argmax(const float* x, size_t n);

}  // namespace engine

#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine {

int32_t argmax(const float* x, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return static_cast<int32_t>(best);
}

Sampler::Sampler(const SamplerConfig& config) : config_(config), rng_(config.seed) {
    if (!(config.temperature >= 0.0f)) throw std::runtime_error("temperature must be >= 0");
    if (!(config.top_p > 0.0f && config.top_p <= 1.0f))
        throw std::runtime_error("top_p must be in (0, 1]");
}

std::vector<Candidate> Sampler::distribution(const float* logits, size_t n) const {
    if (n == 0) throw std::runtime_error("no logits to sample from");
    if (config_.temperature == 0.0f) return {{argmax(logits, n), 1.0f}};

    std::vector<Candidate> c(n);
    for (size_t i = 0; i < n; ++i) c[i] = {static_cast<int32_t>(i), logits[i]};

    // REVIEW(top-k): Keep only the k highest logits. std::partial_sort puts the
    // k largest, in order, at the front without sorting the other ~49,000,
    // which is cheaper than a full sort. Ties are broken by lower id so the
    // result never depends on the sort's internal order.
    auto higher = [](const Candidate& a, const Candidate& b) {
        return a.prob != b.prob ? a.prob > b.prob : a.id < b.id;
    };
    size_t k = (config_.top_k == 0 || config_.top_k > n) ? n : config_.top_k;
    std::partial_sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(k), c.end(), higher);
    c.resize(k);

    // REVIEW(masking): Constrained output (src/constraint.h) forbids tokens by
    // setting their logit to minus infinity. They sort last; drop them so they
    // can never be drawn, not even by the rounding fallback in sample().
    // Hugging Face gives them probability exactly 0, which is the same thing.
    size_t finite = k;
    while (finite > 0 && std::isinf(c[finite - 1].prob) && c[finite - 1].prob < 0) --finite;
    if (finite == 0) throw std::runtime_error("every token is masked out");
    k = finite;
    c.resize(k);

    // REVIEW(temperature): softmax(logits / T). T < 1 widens the gaps between
    // logits, so the top tokens take even more of the probability (more
    // predictable); T > 1 shrinks the gaps (more varied, more mistakes).
    // As T -> 0 this becomes greedy. Subtracting the max first, as in
    // ops.cpp's softmax, keeps exp() from overflowing.
    const double max_logit = c[0].prob;  // sorted, so the first is the largest
    double sum = 0.0;
    std::vector<double> p(k);
    for (size_t i = 0; i < k; ++i) {
        p[i] = std::exp((c[i].prob - max_logit) / config_.temperature);
        sum += p[i];
    }
    for (size_t i = 0; i < k; ++i) p[i] /= sum;

    // REVIEW(top-p): "Nucleus" sampling. Walk down the list from the most
    // likely token and stop as soon as the total reaches p. When the model is
    // confident, few tokens survive; when it is unsure, many do. A fixed k
    // cannot adapt like that. The top token always survives.
    size_t keep = k;
    if (config_.top_p < 1.0f) {
        double cumulative = 0.0;
        for (size_t i = 0; i < k; ++i) {
            cumulative += p[i];
            if (cumulative >= config_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    double kept = 0.0;
    for (size_t i = 0; i < keep; ++i) kept += p[i];
    c.resize(keep);
    for (size_t i = 0; i < keep; ++i) c[i].prob = static_cast<float>(p[i] / kept);
    return c;
}

// REVIEW(rng): std::mt19937_64 gives the same sequence of 64-bit numbers for
// the same seed on every platform. std::uniform_real_distribution does NOT
// (each standard library may implement it differently), so we convert by
// hand: the top 53 bits, divided by 2^53, give a double in [0, 1) that is
// identical everywhere. Same seed, same text, on any machine.
double Sampler::uniform() {
    return static_cast<double>(rng_() >> 11) * (1.0 / 9007199254740992.0);  // 2^53
}

// REVIEW(inverse-cdf): To draw from probabilities p0, p1, p2, ..., lay them
// end to end on [0, 1) and see where a uniform random number lands. Token i
// is chosen when u falls in its segment, which happens with probability p_i.
int32_t Sampler::sample(const float* logits, size_t n) {
    if (config_.temperature == 0.0f) return argmax(logits, n);
    const std::vector<Candidate> c = distribution(logits, n);
    const double u = uniform();
    double cumulative = 0.0;
    for (const Candidate& cand : c) {
        cumulative += cand.prob;
        if (u < cumulative) return cand.id;
    }
    return c.back().id;  // only reached through float rounding when u is just below 1
}

}  // namespace engine

// The transformer itself: turns token ids into next-token scores (logits).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "sampler.h"
#include "tensor.h"
#include "weights.h"

namespace engine {

class Model {
public:
    // Keeps pointers into `weights`, which must outlive the Model.
    explicit Model(const WeightFile& weights);

    const ModelConfig& config() const { return config_; }

    // Runs the full forward pass over `ids`.
    //
    // Returns logits: one row per token position (or a single row for the last
    // position if `last_only`), vocab_size columns. Row t scores every possible
    // token as the one that follows ids[0..t].
    //
    // If `hidden_out` is given it receives the hidden state after the
    // embedding and after each layer (n_layers + 1 matrices), for debugging.
    Matrix forward(const std::vector<int32_t>& ids,
                   bool last_only = false,
                   std::vector<Matrix>* hidden_out = nullptr) const;

    // Greedy decoding: repeatedly append the highest-scoring next token.
    // Recomputes the whole sequence every step. Slow on purpose for now; the
    // KV cache fixes this.
    //
    // If `on_token` is given it is called with each new token as soon as it is
    // chosen; returning false stops generation early (e.g. at end-of-text).
    std::vector<int32_t> generate_greedy(
        std::vector<int32_t> ids, size_t n_new,
        const std::function<bool(int32_t)>& on_token = nullptr) const;

    // Same loop, with the next token chosen by `sampler` (which may be random).
    std::vector<int32_t> generate(
        std::vector<int32_t> ids, size_t n_new, Sampler& sampler,
        const std::function<bool(int32_t)>& on_token = nullptr) const;

private:
    struct Layer {
        const float* attn_norm;   // [hidden]
        const float* q_proj;      // [hidden, hidden]
        const float* k_proj;      // [kv_dim, hidden]
        const float* v_proj;      // [kv_dim, hidden]
        const float* o_proj;      // [hidden, hidden]
        const float* mlp_norm;    // [hidden]
        const float* gate_proj;   // [intermediate, hidden]
        const float* up_proj;     // [intermediate, hidden]
        const float* down_proj;   // [hidden, intermediate]
    };

    Matrix attention(const Matrix& x, const Layer& layer) const;
    Matrix mlp(const Matrix& x, const Layer& layer) const;

    ModelConfig config_;
    size_t head_dim_;
    size_t kv_dim_;                 // n_kv_heads * head_dim
    const float* embed_;            // [vocab, hidden]
    const float* final_norm_;       // [hidden]
    const float* lm_head_;          // [vocab, hidden]; equals embed_ if tied
    std::vector<Layer> layers_;
    std::vector<float> inv_freq_;   // [head_dim / 2], for RoPE
};

}  // namespace engine

// The transformer itself: turns token ids into next-token scores (logits).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "backend.h"
#include "ops.h"
#include "sampler.h"
#include "tensor.h"
#include "weights.h"

namespace engine {

// REVIEW(kv-cache): The keys and values of every earlier token, per layer.
// With a causal mask, token t's key and value never change once computed
// (later tokens cannot affect them), so recomputing them for every new token
// is wasted work. The cache stores them; each step then computes q, k and v
// for the NEW token only and attends over the stored keys and values.
// Queries are not cached: each query is used once, by its own token.
// Memory: 2 (k and v) x n_layers x kv_dim floats per token, which is
// 2 x 30 x 192 x 4 bytes = 46 KB per token for SmolLM2-135M. Grouped-query
// attention (3 kv heads instead of 9) makes this 3x smaller.
class KVCache {
public:
    // Room for `capacity` tokens. Memory is allocated up front, by the backend
    // of the model it will be used with (Model::backend()).
    KVCache(const ModelConfig& config, size_t capacity,
            std::shared_ptr<Backend> backend = cpu_backend());
    // REVIEW(deep-copy): Copying a Tensor only copies its handle, so the
    // default copy of a cache would share memory with the original and the two
    // would overwrite each other. Copying a cache therefore copies the numbers.
    // Moving one just hands over the handles.
    KVCache(const KVCache& other);
    KVCache& operator=(const KVCache& other);
    KVCache(KVCache&&) = default;
    KVCache& operator=(KVCache&&) = default;

    size_t size() const { return len_; }          // tokens stored so far
    size_t capacity() const { return capacity_; }
    void clear() { len_ = 0; }

    // Replaces this cache's contents with the first n positions of `src`
    // (same model; n must fit). Used by the prefix cache.
    void copy_prefix(const KVCache& src, size_t n);
    // A new cache holding exactly the first n positions of this one.
    KVCache prefix(size_t n) const;
    size_t bytes() const;  // memory held (all positions, keys and values)

private:
    friend class Model;
    KVCache() = default;  // empty; only for prefix()
    std::shared_ptr<Backend> backend_;
    size_t capacity_ = 0;
    size_t len_ = 0;
    std::vector<Tensor> k_;  // per layer: [capacity, kv_dim], rows are positions
    std::vector<Tensor> v_;
};

// One sequence in a batched forward pass: its new tokens and its own cache.
struct BatchItem {
    const int32_t* ids;  // the new tokens (not owned)
    size_t n_ids;
    KVCache* cache;      // each item needs a different cache
};

class Model {
public:
    // Keeps pointers into `weights`, which must outlive the Model. All math
    // runs on `backend`; a GPU backend copies the weights to its own memory.
    explicit Model(const WeightFile& weights, std::shared_ptr<Backend> backend = cpu_backend());

    const ModelConfig& config() const { return config_; }
    const std::shared_ptr<Backend>& backend() const { return backend_; }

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

    // Runs the forward pass on `new_ids` only, as positions cache.size(),
    // cache.size() + 1, ...; earlier positions come from the cache, and the new
    // keys and values are appended to it. Returns logits for the new tokens.
    // Feeding a sequence in pieces gives the same logits as feeding it whole.
    Matrix forward(const std::vector<int32_t>& new_ids, KVCache& cache,
                   bool last_only = false,
                   std::vector<Matrix>* hidden_out = nullptr) const;

    // REVIEW(batching): Several sequences in ONE forward pass. Each item's new
    // tokens become rows of the same matrices, so every weight matrix is read
    // once for the whole batch; decode is limited by reading weights, so B
    // sequences cost little more than one. Attention is the only step where
    // rows interact, and it is done per item with that item's own cache and
    // positions. Items may mix prompts and single decode tokens. Returns one
    // row of logits per item, for its last new token. Each row's numbers are
    // bit-identical to running that item alone.
    Matrix forward_batch(const std::vector<BatchItem>& items) const;

    // Greedy decoding: repeatedly append the highest-scoring next token.
    //
    // If `on_token` is given it is called with each new token as soon as it is
    // chosen; returning false stops generation early (e.g. at end-of-text).
    std::vector<int32_t> generate_greedy(
        std::vector<int32_t> ids, size_t n_new,
        const std::function<bool(int32_t)>& on_token = nullptr) const;

    // Same loop, with the next token chosen by `sampler` (which may be random).
    // With `use_cache` false every step reruns the whole sequence (the slow
    // baseline the KV cache is measured against).
    std::vector<int32_t> generate(
        std::vector<int32_t> ids, size_t n_new, Sampler& sampler,
        const std::function<bool(int32_t)>& on_token = nullptr,
        bool use_cache = true) const;

private:
    struct Layer {
        Tensor attn_norm;   // [1, hidden]
        Weight q_proj;      // [hidden, hidden]
        Weight k_proj;      // [kv_dim, hidden]
        Weight v_proj;      // [kv_dim, hidden]
        Weight o_proj;      // [hidden, hidden]
        Tensor mlp_norm;    // [1, hidden]
        Weight gate_proj;   // [intermediate, hidden]
        Weight up_proj;     // [intermediate, hidden]
        Weight down_proj;   // [hidden, intermediate]
    };

    Matrix run(const std::vector<BatchItem>& items, bool last_only,
               std::vector<Matrix>* hidden_out) const;
    Tensor attention(const Tensor& x, const Layer& layer, size_t li,
                     const std::vector<BatchItem>& items, const std::vector<size_t>& offsets,
                     const std::vector<size_t>& starts, const std::vector<int32_t>& positions) const;
    Tensor mlp(const Tensor& x, const Layer& layer) const;

    std::shared_ptr<Backend> backend_;
    ModelConfig config_;
    size_t head_dim_;
    size_t kv_dim_;                 // n_kv_heads * head_dim
    Weight embed_;                  // [vocab, hidden]
    Tensor final_norm_;             // [1, hidden]
    Weight lm_head_;                // [vocab, hidden]; the same memory as embed_ if tied
    std::vector<Layer> layers_;
    Tensor inv_freq_;               // [1, head_dim / 2], for RoPE
};

}  // namespace engine

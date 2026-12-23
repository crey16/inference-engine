#include "model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "ops.h"

namespace engine {

namespace {

// Fetches a weight and checks its shape against what the config implies, so a
// mismatched file fails here with a clear message and not as garbage output.
const float* weight(const WeightFile& file, const std::string& name,
                    std::vector<uint64_t> expected_shape) {
    const TensorView& t = file.get(name);
    if (t.shape != expected_shape) throw std::runtime_error(name + ": unexpected shape");
    return t.f32();
}

// Same check for a weight matrix, which may be float32 or float16.
WeightRef matrix(const WeightFile& file, const std::string& name,
                 std::vector<uint64_t> expected_shape) {
    const TensorView& t = file.get(name);
    if (t.shape != expected_shape) throw std::runtime_error(name + ": unexpected shape");
    if (t.dtype == DType::F16) return WeightRef(t.f16());
    if (t.dtype == DType::Q8_0) return WeightRef(t.q8_0());
    return WeightRef(t.f32());
}

void add_in_place(Matrix& a, const Matrix& b) {
    for (size_t i = 0; i < a.data.size(); ++i) a.data[i] += b.data[i];
}

}  // namespace

KVCache::KVCache(const ModelConfig& config, size_t capacity) : capacity_(capacity) {
    const size_t kv_dim = config.n_kv_heads * (config.hidden_size / config.n_heads);
    for (uint32_t i = 0; i < config.n_layers; ++i) {
        k_.emplace_back(capacity, kv_dim);
        v_.emplace_back(capacity, kv_dim);
    }
}

Model::Model(const WeightFile& file) : config_(file.config()) {
    const uint64_t H = config_.hidden_size;
    const uint64_t V = config_.vocab_size;
    const uint64_t I = config_.intermediate_size;

    if (config_.n_heads == 0 || H % config_.n_heads != 0)
        throw std::runtime_error("hidden_size is not divisible by n_heads");
    if (config_.n_kv_heads == 0 || config_.n_heads % config_.n_kv_heads != 0)
        throw std::runtime_error("n_heads is not divisible by n_kv_heads");
    head_dim_ = H / config_.n_heads;
    if (head_dim_ % 2 != 0) throw std::runtime_error("head_dim must be even for RoPE");
    kv_dim_ = config_.n_kv_heads * head_dim_;
    const uint64_t K = kv_dim_;

    embed_ = matrix(file, "model.embed_tokens.weight", {V, H});
    final_norm_ = weight(file, "model.norm.weight", {H});
    lm_head_ = config_.tie_word_embeddings ? embed_ : matrix(file, "lm_head.weight", {V, H});

    for (uint32_t i = 0; i < config_.n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l{};
        l.attn_norm = weight(file, p + "input_layernorm.weight", {H});
        l.q_proj = matrix(file, p + "self_attn.q_proj.weight", {H, H});
        l.k_proj = matrix(file, p + "self_attn.k_proj.weight", {K, H});
        l.v_proj = matrix(file, p + "self_attn.v_proj.weight", {K, H});
        l.o_proj = matrix(file, p + "self_attn.o_proj.weight", {H, H});
        l.mlp_norm = weight(file, p + "post_attention_layernorm.weight", {H});
        l.gate_proj = matrix(file, p + "mlp.gate_proj.weight", {I, H});
        l.up_proj = matrix(file, p + "mlp.up_proj.weight", {I, H});
        l.down_proj = matrix(file, p + "mlp.down_proj.weight", {H, I});
        layers_.push_back(l);
    }

    inv_freq_.resize(head_dim_ / 2);
    for (size_t i = 0; i < inv_freq_.size(); ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim_);
        inv_freq_[i] = 1.0f / std::pow(config_.rope_theta, exponent);
    }
}

// REVIEW(attention): This function is the idea the whole field is built on.
// For each token, attention answers "which earlier tokens matter to me, and
// what do they say?" in four steps:
//   1. Project every token into a query (what am I looking for?), a key (what
//      do I contain?) and a value (what do I pass on if selected?).
//   2. Score each earlier token: dot(query of t, key of s), scaled.
//   3. Softmax the scores into weights that sum to 1.
//   4. Output the weighted average of the values.
// This is done n_heads times in parallel on separate slices of the vector, so
// different heads can look for different things.
Matrix Model::attention(const Matrix& x, const Layer& layer, Matrix& k_cache, Matrix& v_cache,
                        size_t start_pos) const {
    const size_t T = x.rows;  // new tokens, at positions start_pos .. start_pos + T - 1
    const size_t n_heads = config_.n_heads;
    const size_t hd = head_dim_;

    Matrix q = linear(x, layer.q_proj, config_.hidden_size);
    Matrix k = linear(x, layer.k_proj, kv_dim_);
    Matrix v = linear(x, layer.v_proj, kv_dim_);

    // Position information enters here and only here. Positions are absolute,
    // so a token gets the same rotation whether it arrives alone or in a batch.
    for (size_t t = 0; t < T; ++t) {
        const size_t pos = start_pos + t;
        for (size_t h = 0; h < n_heads; ++h)
            apply_rope(q.row(t) + h * hd, hd, pos, inv_freq_.data());
        for (size_t h = 0; h < config_.n_kv_heads; ++h)
            apply_rope(k.row(t) + h * hd, hd, pos, inv_freq_.data());
        // Append this token's key and value to the cache.
        std::copy(k.row(t), k.row(t) + kv_dim_, k_cache.row(pos));
        std::copy(v.row(t), v.row(t) + kv_dim_, v_cache.row(pos));
    }

    // REVIEW(gqa): "Grouped-query attention". There are fewer key/value heads
    // than query heads (3 versus 9 in SmolLM2-135M), so several query heads
    // share one key/value head. It shrinks k and v, which matters
    // because k and v are exactly what the KV cache stores.
    const size_t group = n_heads / config_.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // REVIEW(parallel-heads): Heads are independent and each writes its own
    // slice of `out`, so they are split across threads. Every value is still
    // computed by one thread in the same order: results do not depend on the
    // thread count. Each chunk of heads has its own scores buffer.
    Matrix out(T, config_.hidden_size);
    parallel_for(n_heads, [&](size_t h_begin, size_t h_end) {
        std::vector<float> scores(start_pos + T);
        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t kv_h = h / group;
            for (size_t t = 0; t < T; ++t) {
                const size_t pos = start_pos + t;
                const float* q_vec = q.row(t) + h * hd;

                // REVIEW(causal-mask): s only runs up to pos. A token may look at
                // itself and at earlier tokens, never at later ones. That is what
                // makes the model usable for generation, and it is also why
                // earlier tokens' keys and values never change when a token is
                // appended, which is what makes the KV cache valid.
                for (size_t s = 0; s <= pos; ++s)
                    scores[s] = dot(q_vec, k_cache.row(s) + kv_h * hd, hd) * scale;
                softmax(scores.data(), pos + 1);

                float* out_vec = out.row(t) + h * hd;
                for (size_t s = 0; s <= pos; ++s) {
                    const float* v_vec = v_cache.row(s) + kv_h * hd;
                    for (size_t i = 0; i < hd; ++i) out_vec[i] += scores[s] * v_vec[i];
                }
            }
        }
    });
    return linear(out, layer.o_proj, config_.hidden_size);
}

// The feed-forward block: widen, apply a gated non-linearity, narrow again.
// Each token is processed on its own here; tokens only interact in attention.
Matrix Model::mlp(const Matrix& x, const Layer& layer) const {
    Matrix gate = linear(x, layer.gate_proj, config_.intermediate_size);
    Matrix up = linear(x, layer.up_proj, config_.intermediate_size);
    for (size_t i = 0; i < gate.data.size(); ++i) gate.data[i] = silu(gate.data[i]) * up.data[i];
    return linear(gate, layer.down_proj, config_.hidden_size);
}

// REVIEW(forward): The whole model, top to bottom:
//   ids -> look up one vector per token (embedding)
//       -> 30 times: h += attention(norm(h));  h += mlp(norm(h))
//       -> final norm -> multiply by the output matrix -> logits
// The "h +=" is the residual connection: each block adds a correction to a
// running vector instead of replacing it.
Matrix Model::forward(const std::vector<int32_t>& ids, bool last_only,
                      std::vector<Matrix>* hidden_out) const {
    KVCache cache(config_, ids.size());
    return forward(ids, cache, last_only, hidden_out);
}

Matrix Model::forward(const std::vector<int32_t>& ids, KVCache& cache, bool last_only,
                      std::vector<Matrix>* hidden_out) const {
    if (ids.empty()) throw std::runtime_error("forward() needs at least one token");
    if (cache.k_.size() != layers_.size() || cache.k_[0].cols != kv_dim_)
        throw std::runtime_error("KV cache was made for a different model");
    const size_t start = cache.size();
    if (start + ids.size() > cache.capacity()) throw std::runtime_error("KV cache is full");
    if (start + ids.size() > config_.max_position_embeddings)
        throw std::runtime_error("sequence is longer than the model supports");

    const size_t T = ids.size();
    const size_t H = config_.hidden_size;

    Matrix h(T, H);
    for (size_t t = 0; t < T; ++t) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= config_.vocab_size)
            throw std::runtime_error("token id out of range");
        weight_row(embed_, static_cast<size_t>(ids[t]), H, h.row(t));
    }
    if (hidden_out) hidden_out->push_back(h);

    for (size_t li = 0; li < layers_.size(); ++li) {
        const Layer& layer = layers_[li];
        add_in_place(h, attention(rmsnorm(h, layer.attn_norm, config_.rms_norm_eps), layer,
                                  cache.k_[li], cache.v_[li], start));
        add_in_place(h, mlp(rmsnorm(h, layer.mlp_norm, config_.rms_norm_eps), layer));
        if (hidden_out) hidden_out->push_back(h);
    }
    cache.len_ = start + T;  // only once every layer has stored its keys and values

    Matrix normed = rmsnorm(h, final_norm_, config_.rms_norm_eps);
    if (last_only) {
        Matrix last(1, H);
        for (size_t i = 0; i < H; ++i) last.row(0)[i] = normed.row(T - 1)[i];
        return linear(last, lm_head_, config_.vocab_size);
    }
    return linear(normed, lm_head_, config_.vocab_size);
}

// REVIEW(prefill-decode): Generation with a cache has two phases.
// Prefill: the whole prompt goes through at once (T rows per matrix multiply,
// which keeps the arithmetic units busy). Decode: one token per step, so each
// step is a single row times every weight matrix: the time is dominated by
// reading the weights from memory, not by arithmetic. "Time to first token"
// measures prefill; "tokens per second" measures decode.
std::vector<int32_t> Model::generate(std::vector<int32_t> ids, size_t n_new, Sampler& sampler,
                                     const std::function<bool(int32_t)>& on_token,
                                     bool use_cache) const {
    if (!use_cache) {
        for (size_t step = 0; step < n_new; ++step) {
            const Matrix logits = forward(ids, /*last_only=*/true);  // the whole sequence
            ids.push_back(sampler.sample(logits.row(0), logits.cols));
            if (on_token && !on_token(ids.back())) break;
        }
        return ids;
    }

    KVCache cache(config_, ids.size() + n_new);
    std::vector<int32_t> pending = ids;  // tokens not yet in the cache
    for (size_t step = 0; step < n_new; ++step) {
        const Matrix logits = forward(pending, cache, /*last_only=*/true);
        ids.push_back(sampler.sample(logits.row(0), logits.cols));
        if (on_token && !on_token(ids.back())) break;
        pending.assign(1, ids.back());
    }
    return ids;
}

std::vector<int32_t> Model::generate_greedy(std::vector<int32_t> ids, size_t n_new,
                                            const std::function<bool(int32_t)>& on_token) const {
    Sampler greedy(SamplerConfig{});  // temperature 0
    return generate(std::move(ids), n_new, greedy, on_token);
}

}  // namespace engine

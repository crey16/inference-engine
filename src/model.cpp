#include "model.h"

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

void add_in_place(Matrix& a, const Matrix& b) {
    for (size_t i = 0; i < a.data.size(); ++i) a.data[i] += b.data[i];
}

}  // namespace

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

    embed_ = weight(file, "model.embed_tokens.weight", {V, H});
    final_norm_ = weight(file, "model.norm.weight", {H});
    lm_head_ = config_.tie_word_embeddings ? embed_ : weight(file, "lm_head.weight", {V, H});

    for (uint32_t i = 0; i < config_.n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l{};
        l.attn_norm = weight(file, p + "input_layernorm.weight", {H});
        l.q_proj = weight(file, p + "self_attn.q_proj.weight", {H, H});
        l.k_proj = weight(file, p + "self_attn.k_proj.weight", {K, H});
        l.v_proj = weight(file, p + "self_attn.v_proj.weight", {K, H});
        l.o_proj = weight(file, p + "self_attn.o_proj.weight", {H, H});
        l.mlp_norm = weight(file, p + "post_attention_layernorm.weight", {H});
        l.gate_proj = weight(file, p + "mlp.gate_proj.weight", {I, H});
        l.up_proj = weight(file, p + "mlp.up_proj.weight", {I, H});
        l.down_proj = weight(file, p + "mlp.down_proj.weight", {H, I});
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
Matrix Model::attention(const Matrix& x, const Layer& layer) const {
    const size_t T = x.rows;
    const size_t n_heads = config_.n_heads;
    const size_t hd = head_dim_;

    Matrix q = linear(x, layer.q_proj, config_.hidden_size);
    Matrix k = linear(x, layer.k_proj, kv_dim_);
    Matrix v = linear(x, layer.v_proj, kv_dim_);

    // Position information enters here and only here.
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < n_heads; ++h)
            apply_rope(q.row(t) + h * hd, hd, t, inv_freq_.data());
        for (size_t h = 0; h < config_.n_kv_heads; ++h)
            apply_rope(k.row(t) + h * hd, hd, t, inv_freq_.data());
    }

    // REVIEW(gqa): "Grouped-query attention". There are fewer key/value heads
    // than query heads (3 versus 9 in SmolLM2-135M), so several query heads
    // share one key/value head. It shrinks k and v, which matters later
    // because k and v are exactly what the KV cache stores.
    const size_t group = n_heads / config_.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    Matrix out(T, config_.hidden_size);
    std::vector<float> scores(T);
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t kv_h = h / group;
        for (size_t t = 0; t < T; ++t) {
            const float* q_vec = q.row(t) + h * hd;

            // REVIEW(causal-mask): s only runs up to t. A token may look at
            // itself and at earlier tokens, never at later ones. That is what
            // makes the model usable for generation, and it is also why
            // earlier tokens' results never change when a token is appended.
            // Hold on to that fact; the KV cache depends on it.
            for (size_t s = 0; s <= t; ++s)
                scores[s] = dot(q_vec, k.row(s) + kv_h * hd, hd) * scale;
            softmax(scores.data(), t + 1);

            float* out_vec = out.row(t) + h * hd;
            for (size_t s = 0; s <= t; ++s) {
                const float* v_vec = v.row(s) + kv_h * hd;
                for (size_t i = 0; i < hd; ++i) out_vec[i] += scores[s] * v_vec[i];
            }
        }
    }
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
    if (ids.empty()) throw std::runtime_error("forward() needs at least one token");
    if (ids.size() > config_.max_position_embeddings)
        throw std::runtime_error("sequence is longer than the model supports");

    const size_t T = ids.size();
    const size_t H = config_.hidden_size;

    Matrix h(T, H);
    for (size_t t = 0; t < T; ++t) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= config_.vocab_size)
            throw std::runtime_error("token id out of range");
        const float* src = embed_ + static_cast<size_t>(ids[t]) * H;
        for (size_t i = 0; i < H; ++i) h.row(t)[i] = src[i];
    }
    if (hidden_out) hidden_out->push_back(h);

    for (const Layer& layer : layers_) {
        add_in_place(h, attention(rmsnorm(h, layer.attn_norm, config_.rms_norm_eps), layer));
        add_in_place(h, mlp(rmsnorm(h, layer.mlp_norm, config_.rms_norm_eps), layer));
        if (hidden_out) hidden_out->push_back(h);
    }

    Matrix normed = rmsnorm(h, final_norm_, config_.rms_norm_eps);
    if (last_only) {
        Matrix last(1, H);
        for (size_t i = 0; i < H; ++i) last.row(0)[i] = normed.row(T - 1)[i];
        return linear(last, lm_head_, config_.vocab_size);
    }
    return linear(normed, lm_head_, config_.vocab_size);
}

std::vector<int32_t> Model::generate(std::vector<int32_t> ids, size_t n_new, Sampler& sampler,
                                     const std::function<bool(int32_t)>& on_token) const {
    for (size_t step = 0; step < n_new; ++step) {
        const Matrix logits = forward(ids, /*last_only=*/true);
        ids.push_back(sampler.sample(logits.row(0), logits.cols));
        if (on_token && !on_token(ids.back())) break;
    }
    return ids;
}

std::vector<int32_t> Model::generate_greedy(std::vector<int32_t> ids, size_t n_new,
                                            const std::function<bool(int32_t)>& on_token) const {
    Sampler greedy(SamplerConfig{});  // temperature 0
    return generate(std::move(ids), n_new, greedy, on_token);
}

}  // namespace engine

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
    if (t.dtype == DType::Q4_0) return WeightRef(t.q4_0());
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

void KVCache::copy_prefix(const KVCache& src, size_t n) {
    if (n > src.len_ || n > capacity_ || src.k_.size() != k_.size() ||
        (!k_.empty() && src.k_[0].cols != k_[0].cols))
        throw std::runtime_error("copy_prefix: caches do not match");
    for (size_t l = 0; l < k_.size(); ++l) {
        const size_t count = n * k_[l].cols;
        std::copy(src.k_[l].data.begin(), src.k_[l].data.begin() + static_cast<std::ptrdiff_t>(count),
                  k_[l].data.begin());
        std::copy(src.v_[l].data.begin(), src.v_[l].data.begin() + static_cast<std::ptrdiff_t>(count),
                  v_[l].data.begin());
    }
    len_ = n;
}

KVCache KVCache::prefix(size_t n) const {
    if (n > len_) throw std::runtime_error("prefix: longer than the cache");
    KVCache out;
    for (size_t l = 0; l < k_.size(); ++l) {
        out.k_.emplace_back(n, k_[l].cols);
        out.v_.emplace_back(n, v_[l].cols);
    }
    out.capacity_ = n;
    out.copy_prefix(*this, n);
    return out;
}

size_t KVCache::bytes() const {
    size_t b = 0;
    for (size_t l = 0; l < k_.size(); ++l) b += (k_[l].data.size() + v_[l].data.size()) * sizeof(float);
    return b;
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
Matrix Model::attention(const Matrix& x, const Layer& layer, size_t li,
                        const std::vector<BatchItem>& items, const std::vector<size_t>& offsets,
                        const std::vector<size_t>& starts) const {
    const size_t n_heads = config_.n_heads;
    const size_t hd = head_dim_;

    Matrix q = linear(x, layer.q_proj, config_.hidden_size);
    Matrix k = linear(x, layer.k_proj, kv_dim_);
    Matrix v = linear(x, layer.v_proj, kv_dim_);

    // Position information enters here and only here. Positions are absolute,
    // so a token gets the same rotation whether it arrives alone or in a batch.
    size_t longest = 0;  // longest context of any item, for the scores buffer
    for (size_t b = 0; b < items.size(); ++b) {
        Matrix& k_cache = items[b].cache->k_[li];
        Matrix& v_cache = items[b].cache->v_[li];
        for (size_t t = 0; t < items[b].n_ids; ++t) {
            const size_t row = offsets[b] + t;
            const size_t pos = starts[b] + t;
            for (size_t h = 0; h < n_heads; ++h)
                apply_rope(q.row(row) + h * hd, hd, pos, inv_freq_.data());
            for (size_t h = 0; h < config_.n_kv_heads; ++h)
                apply_rope(k.row(row) + h * hd, hd, pos, inv_freq_.data());
            // Append this token's key and value to its sequence's cache.
            std::copy(k.row(row), k.row(row) + kv_dim_, k_cache.row(pos));
            std::copy(v.row(row), v.row(row) + kv_dim_, v_cache.row(pos));
        }
        longest = std::max(longest, starts[b] + items[b].n_ids);
    }

    // REVIEW(gqa): "Grouped-query attention". There are fewer key/value heads
    // than query heads (3 versus 9 in SmolLM2-135M), so several query heads
    // share one key/value head. It shrinks k and v, which matters
    // because k and v are exactly what the KV cache stores.
    const size_t group = n_heads / config_.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // REVIEW(parallel-heads): (item, head) pairs are independent and each
    // writes its own slice of `out`, so they are split across threads. Every
    // value is still computed by one thread in the same order: results do not
    // depend on the thread count or the batch. Each chunk has its own scores.
    Matrix out(x.rows, config_.hidden_size);
    parallel_for(items.size() * n_heads, [&](size_t task_begin, size_t task_end) {
        std::vector<float> scores(longest);
        for (size_t task = task_begin; task < task_end; ++task) {
            const size_t b = task / n_heads;
            const size_t h = task % n_heads;
            const size_t kv_h = h / group;
            const Matrix& k_cache = items[b].cache->k_[li];
            const Matrix& v_cache = items[b].cache->v_[li];
            for (size_t t = 0; t < items[b].n_ids; ++t) {
                const size_t pos = starts[b] + t;
                const float* q_vec = q.row(offsets[b] + t) + h * hd;

                // REVIEW(causal-mask): s only runs up to pos. A token may look at
                // itself and at earlier tokens, never at later ones. That is what
                // makes the model usable for generation, and it is also why
                // earlier tokens' keys and values never change when a token is
                // appended, which is what makes the KV cache valid.
                for (size_t s = 0; s <= pos; ++s)
                    scores[s] = dot(q_vec, k_cache.row(s) + kv_h * hd, hd) * scale;
                softmax(scores.data(), pos + 1);

                float* out_vec = out.row(offsets[b] + t) + h * hd;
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
    return run({BatchItem{ids.data(), ids.size(), &cache}}, last_only, hidden_out);
}

Matrix Model::forward_batch(const std::vector<BatchItem>& items) const {
    return run(items, /*last_only=*/true, nullptr);
}

Matrix Model::run(const std::vector<BatchItem>& items, bool last_only,
                  std::vector<Matrix>* hidden_out) const {
    if (items.empty()) throw std::runtime_error("forward() needs at least one sequence");
    std::vector<size_t> offsets, starts;  // first row of each item; its first position
    size_t T = 0;
    for (const BatchItem& item : items) {
        if (item.n_ids == 0) throw std::runtime_error("forward() needs at least one token");
        const KVCache& cache = *item.cache;
        if (cache.k_.size() != layers_.size() || cache.k_[0].cols != kv_dim_)
            throw std::runtime_error("KV cache was made for a different model");
        const size_t start = cache.size();
        if (start + item.n_ids > cache.capacity()) throw std::runtime_error("KV cache is full");
        if (start + item.n_ids > config_.max_position_embeddings)
            throw std::runtime_error("sequence is longer than the model supports");
        for (const BatchItem& other : items)
            if (&other != &item && other.cache == item.cache)
                throw std::runtime_error("two batch items share a KV cache");
        offsets.push_back(T);
        starts.push_back(start);
        T += item.n_ids;
    }
    const size_t H = config_.hidden_size;

    Matrix h(T, H);
    for (size_t b = 0; b < items.size(); ++b)
        for (size_t t = 0; t < items[b].n_ids; ++t) {
            const int32_t id = items[b].ids[t];
            if (id < 0 || static_cast<uint32_t>(id) >= config_.vocab_size)
                throw std::runtime_error("token id out of range");
            weight_row(embed_, static_cast<size_t>(id), H, h.row(offsets[b] + t));
        }
    if (hidden_out) hidden_out->push_back(h);

    for (size_t li = 0; li < layers_.size(); ++li) {
        const Layer& layer = layers_[li];
        add_in_place(h, attention(rmsnorm(h, layer.attn_norm, config_.rms_norm_eps), layer, li,
                                  items, offsets, starts));
        add_in_place(h, mlp(rmsnorm(h, layer.mlp_norm, config_.rms_norm_eps), layer));
        if (hidden_out) hidden_out->push_back(h);
    }
    // Only once every layer has stored its keys and values.
    for (size_t b = 0; b < items.size(); ++b) items[b].cache->len_ = starts[b] + items[b].n_ids;

    Matrix normed = rmsnorm(h, final_norm_, config_.rms_norm_eps);
    if (last_only) {
        Matrix last(items.size(), H);
        for (size_t b = 0; b < items.size(); ++b) {
            const float* src = normed.row(offsets[b] + items[b].n_ids - 1);
            std::copy(src, src + H, last.row(b));
        }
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

#include "model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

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

}  // namespace

KVCache::KVCache(const ModelConfig& config, size_t capacity, std::shared_ptr<Backend> backend)
    : backend_(std::move(backend)), capacity_(capacity) {
    const size_t kv_dim = config.n_kv_heads * (config.hidden_size / config.n_heads);
    for (uint32_t i = 0; i < config.n_layers; ++i) {
        k_.push_back(backend_->alloc(capacity, kv_dim));
        v_.push_back(backend_->alloc(capacity, kv_dim));
    }
}

KVCache::KVCache(const KVCache& other) : backend_(other.backend_), capacity_(other.capacity_) {
    for (size_t l = 0; l < other.k_.size(); ++l) {
        k_.push_back(backend_->alloc(capacity_, other.k_[l].cols));
        v_.push_back(backend_->alloc(capacity_, other.v_[l].cols));
    }
    copy_prefix(other, other.len_);
}

KVCache& KVCache::operator=(const KVCache& other) {
    if (this != &other) *this = KVCache(other);  // copy, then move the copy in
    return *this;
}

void KVCache::copy_prefix(const KVCache& src, size_t n) {
    if (n > src.len_ || n > capacity_ || src.backend_ != backend_ || src.k_.size() != k_.size() ||
        (!k_.empty() && src.k_[0].cols != k_[0].cols))
        throw std::runtime_error("copy_prefix: caches do not match");
    for (size_t l = 0; n > 0 && l < k_.size(); ++l) {
        backend_->copy_rows(src.k_[l], 0, k_[l], 0, n);
        backend_->copy_rows(src.v_[l], 0, v_[l], 0, n);
    }
    len_ = n;
}

KVCache KVCache::prefix(size_t n) const {
    if (n > len_) throw std::runtime_error("prefix: longer than the cache");
    KVCache out;
    out.backend_ = backend_;
    for (size_t l = 0; l < k_.size(); ++l) {
        out.k_.push_back(backend_->alloc(n, k_[l].cols));
        out.v_.push_back(backend_->alloc(n, v_[l].cols));
    }
    out.capacity_ = n;
    out.copy_prefix(*this, n);
    return out;
}

size_t KVCache::bytes() const {
    size_t b = 0;
    for (size_t l = 0; l < k_.size(); ++l) b += (k_[l].size() + v_[l].size()) * sizeof(float);
    return b;
}

Model::Model(const WeightFile& file, std::shared_ptr<Backend> backend)
    : backend_(std::move(backend)), config_(file.config()) {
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

    auto place = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        return backend_->place(matrix(file, name, {rows, cols}), rows, cols);
    };
    auto vec = [&](const std::string& name) {
        return backend_->upload(weight(file, name, {H}), 1, H);
    };
    embed_ = place("model.embed_tokens.weight", V, H);
    final_norm_ = vec("model.norm.weight");
    lm_head_ = config_.tie_word_embeddings ? embed_ : place("lm_head.weight", V, H);

    for (uint32_t i = 0; i < config_.n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l{};
        l.attn_norm = vec(p + "input_layernorm.weight");
        l.q_proj = place(p + "self_attn.q_proj.weight", H, H);
        l.k_proj = place(p + "self_attn.k_proj.weight", K, H);
        l.v_proj = place(p + "self_attn.v_proj.weight", K, H);
        l.o_proj = place(p + "self_attn.o_proj.weight", H, H);
        l.mlp_norm = vec(p + "post_attention_layernorm.weight");
        l.gate_proj = place(p + "mlp.gate_proj.weight", I, H);
        l.up_proj = place(p + "mlp.up_proj.weight", I, H);
        l.down_proj = place(p + "mlp.down_proj.weight", H, I);
        layers_.push_back(std::move(l));
    }

    std::vector<float> inv_freq(head_dim_ / 2);
    for (size_t i = 0; i < inv_freq.size(); ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim_);
        inv_freq[i] = 1.0f / std::pow(config_.rope_theta, exponent);
    }
    inv_freq_ = backend_->upload(inv_freq.data(), 1, inv_freq.size());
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
Tensor Model::attention(const Tensor& x, const Layer& layer, size_t li,
                        const std::vector<BatchItem>& items, const std::vector<size_t>& offsets,
                        const std::vector<size_t>& starts,
                        const std::vector<int32_t>& positions) const {
    Tensor q = backend_->linear(x, layer.q_proj, config_.hidden_size);
    Tensor k = backend_->linear(x, layer.k_proj, kv_dim_);
    const Tensor v = backend_->linear(x, layer.v_proj, kv_dim_);

    // Position information enters here and only here. Positions are absolute,
    // so a token gets the same rotation whether it arrives alone or in a batch.
    backend_->rope(q, head_dim_, positions, inv_freq_);
    backend_->rope(k, head_dim_, positions, inv_freq_);

    // Append the new keys and values to each sequence's cache, then attend
    // over the whole cache (steps 2 to 4 above, in the backend).
    std::vector<AttentionSpan> spans;
    for (size_t b = 0; b < items.size(); ++b) {
        KVCache& cache = *items[b].cache;
        backend_->copy_rows(k, offsets[b], cache.k_[li], starts[b], items[b].n_ids);
        backend_->copy_rows(v, offsets[b], cache.v_[li], starts[b], items[b].n_ids);
        spans.push_back({offsets[b], items[b].n_ids, starts[b], &cache.k_[li], &cache.v_[li]});
    }
    const Tensor out =
        backend_->attention(q, spans, {config_.n_heads, config_.n_kv_heads, head_dim_});
    return backend_->linear(out, layer.o_proj, config_.hidden_size);
}

// The feed-forward block: widen, apply a gated non-linearity, narrow again.
// Each token is processed on its own here; tokens only interact in attention.
Tensor Model::mlp(const Tensor& x, const Layer& layer) const {
    Tensor gate = backend_->linear(x, layer.gate_proj, config_.intermediate_size);
    const Tensor up = backend_->linear(x, layer.up_proj, config_.intermediate_size);
    backend_->silu_mul(gate, up);
    return backend_->linear(gate, layer.down_proj, config_.hidden_size);
}

// REVIEW(forward): The whole model, top to bottom:
//   ids -> look up one vector per token (embedding)
//       -> 30 times: h += attention(norm(h));  h += mlp(norm(h))
//       -> final norm -> multiply by the output matrix -> logits
// The "h +=" is the residual connection: each block adds a correction to a
// running vector instead of replacing it.
Matrix Model::forward(const std::vector<int32_t>& ids, bool last_only,
                      std::vector<Matrix>* hidden_out) const {
    KVCache cache(config_, ids.size(), backend_);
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
        if (cache.backend_ != backend_)
            throw std::runtime_error("KV cache was made for a different backend");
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

    std::vector<int32_t> ids, positions;  // of every row
    for (size_t b = 0; b < items.size(); ++b)
        for (size_t t = 0; t < items[b].n_ids; ++t) {
            const int32_t id = items[b].ids[t];
            if (id < 0 || static_cast<uint32_t>(id) >= config_.vocab_size)
                throw std::runtime_error("token id out of range");
            ids.push_back(id);
            positions.push_back(static_cast<int32_t>(starts[b] + t));
        }

    Tensor h = backend_->embed(embed_, ids, H);
    if (hidden_out) hidden_out->push_back(backend_->download(h));

    const float eps = config_.rms_norm_eps;
    for (size_t li = 0; li < layers_.size(); ++li) {
        const Layer& layer = layers_[li];
        backend_->add(h, attention(backend_->rmsnorm(h, layer.attn_norm, eps), layer, li, items,
                                   offsets, starts, positions));
        backend_->add(h, mlp(backend_->rmsnorm(h, layer.mlp_norm, eps), layer));
        if (hidden_out) hidden_out->push_back(backend_->download(h));
    }
    // Only once every layer has stored its keys and values.
    for (size_t b = 0; b < items.size(); ++b) items[b].cache->len_ = starts[b] + items[b].n_ids;

    if (last_only) {  // keep only each item's last row: the others need no logits
        Tensor last = backend_->alloc(items.size(), H);
        for (size_t b = 0; b < items.size(); ++b)
            backend_->copy_rows(h, offsets[b] + items[b].n_ids - 1, last, b, 1);
        h = last;
    }
    const Tensor normed = backend_->rmsnorm(h, final_norm_, eps);
    return backend_->download(backend_->linear(normed, lm_head_, config_.vocab_size));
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

    KVCache cache(config_, ids.size() + n_new, backend_);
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

#include "backend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(ENGINE_CUDA)
#include "cuda/cuda_backend.h"
#endif

namespace engine {

namespace {

// REVIEW(cpu-tensor): On the CPU a Tensor's storage IS a Matrix, so wrapping
// one costs nothing: the ops in ops.h keep taking and returning Matrix, and
// no numbers are copied on the way in or out.
Tensor wrap(Matrix m) {
    auto owned = std::make_shared<Matrix>(std::move(m));
    Tensor t;
    t.rows = owned->rows;
    t.cols = owned->cols;
    t.data = owned->data.data();
    t.storage = std::move(owned);
    return t;
}
Matrix& mat(const Tensor& t) { return *static_cast<Matrix*>(t.storage.get()); }

class CpuBackend final : public Backend {
public:
    std::string name() const override { return "cpu"; }

    Tensor alloc(size_t rows, size_t cols) override { return wrap(Matrix(rows, cols)); }

    Tensor upload(const float* src, size_t rows, size_t cols) override {
        Matrix m(rows, cols);
        std::copy(src, src + rows * cols, m.data.begin());
        return wrap(std::move(m));
    }

    Matrix download(const Tensor& t) override { return mat(t); }

    void copy_rows(const Tensor& src, size_t src_row, Tensor& dst, size_t dst_row,
                   size_t n) override {
        const float* from = mat(src).row(src_row);
        std::copy(from, from + n * src.cols, mat(dst).row(dst_row));
    }

    // The CPU reads weights straight from the mapped file: nothing to copy.
    Weight place(WeightRef W, size_t, size_t) override { return Weight{W, nullptr}; }

    Tensor embed(const Weight& W, const StepInputs& in, size_t cols) override {
        Matrix h(in.ids.size(), cols);
        for (size_t t = 0; t < in.ids.size(); ++t)
            weight_row(W.ref, static_cast<size_t>(in.ids[t]), cols, h.row(t));
        return wrap(std::move(h));
    }

    void add(Tensor& a, const Tensor& b) override {
        for (size_t i = 0; i < a.size(); ++i) a.data[i] += b.data[i];
    }

    void silu_mul(Tensor& gate, const Tensor& up) override {
        for (size_t i = 0; i < gate.size(); ++i) gate.data[i] = silu(gate.data[i]) * up.data[i];
    }

    Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) override {
        return wrap(engine::rmsnorm(mat(x), weight.data, eps));
    }

    Tensor linear(const Tensor& x, const Weight& W, size_t out_features) override {
        return wrap(engine::linear(mat(x), W.ref, out_features));
    }

    void rope(Tensor& x, size_t head_dim, const StepInputs& in, const Tensor& inv_freq) override {
        for (size_t r = 0; r < x.rows; ++r)
            for (size_t c = 0; c < x.cols; c += head_dim)
                apply_rope(mat(x).row(r) + c, head_dim, static_cast<size_t>(in.positions[r]),
                           inv_freq.data);
    }

    Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, const StepInputs& in,
                     size_t layer, const AttentionShape& shape) override {
        const StepInputs::Cache* caches = &in.caches[layer * in.items.size()];
        for (size_t b = 0; b < in.items.size(); ++b) {
            const StepInputs::Item& item = in.items[b];
            std::copy(mat(k).row(item.row), mat(k).row(item.row + item.n), mat(caches[b].k).row(item.start));
            std::copy(mat(v).row(item.row), mat(v).row(item.row + item.n), mat(caches[b].v).row(item.start));
        }

        const size_t n_heads = shape.n_heads;
        const size_t hd = shape.head_dim;
        // REVIEW(gqa): "Grouped-query attention". There are fewer key/value heads
        // than query heads (3 versus 9 in SmolLM2-135M), so several query heads
        // share one key/value head. It shrinks k and v, which matters
        // because k and v are exactly what the KV cache stores.
        const size_t group = n_heads / shape.n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        size_t longest = 0;  // longest context of any item, for the scores buffer
        for (const StepInputs::Item& s : in.items) longest = std::max(longest, s.start + s.n);

        // REVIEW(parallel-heads): (item, head) pairs are independent and each
        // writes its own slice of `out`, so they are split across threads. Every
        // value is still computed by one thread in the same order: results do not
        // depend on the thread count or the batch. Each chunk has its own scores.
        Matrix out(q.rows, q.cols);
        parallel_for(in.items.size() * n_heads, [&](size_t task_begin, size_t task_end) {
            std::vector<float> scores(longest);
            for (size_t task = task_begin; task < task_end; ++task) {
                const StepInputs::Item& item = in.items[task / n_heads];
                const size_t h = task % n_heads;
                const size_t kv_h = h / group;
                const Matrix& k_cache = mat(caches[task / n_heads].k);
                const Matrix& v_cache = mat(caches[task / n_heads].v);
                for (size_t t = 0; t < item.n; ++t) {
                    const size_t pos = item.start + t;
                    const float* q_vec = mat(q).row(item.row + t) + h * hd;

                    // REVIEW(causal-mask): s only runs up to pos. A token may look at
                    // itself and at earlier tokens, never at later ones. That is what
                    // makes the model usable for generation, and it is also why
                    // earlier tokens' keys and values never change when a token is
                    // appended, which is what makes the KV cache valid.
                    for (size_t s = 0; s <= pos; ++s)
                        scores[s] = dot(q_vec, k_cache.row(s) + kv_h * hd, hd) * scale;
                    softmax(scores.data(), pos + 1);

                    float* out_vec = out.row(item.row + t) + h * hd;
                    for (size_t s = 0; s <= pos; ++s) {
                        const float* v_vec = v_cache.row(s) + kv_h * hd;
                        for (size_t i = 0; i < hd; ++i) out_vec[i] += scores[s] * v_vec[i];
                    }
                }
            }
        });
        return wrap(std::move(out));
    }
};

}  // namespace

std::shared_ptr<Backend> cpu_backend() {
    static const std::shared_ptr<Backend> instance = std::make_shared<CpuBackend>();
    return instance;
}

bool built_with_cuda() {
#if defined(ENGINE_CUDA)
    return true;
#else
    return false;
#endif
}

std::shared_ptr<Backend> make_backend(const std::string& name) {
    if (name == "cpu") return cpu_backend();
    if (name == "cuda") {
#if defined(ENGINE_CUDA)
        return make_cuda_backend();
#else
        throw std::runtime_error("this build has no CUDA backend (configure with -DENGINE_CUDA=ON)");
#endif
    }
    throw std::runtime_error("unknown device \"" + name + "\" (cpu or cuda)");
}

}  // namespace engine

#include "ops.h"

#include <cmath>
#include <memory>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "thread_pool.h"

namespace engine {

namespace {
std::unique_ptr<ThreadPool> g_pool;  // null means single-threaded
}  // namespace

void set_num_threads(size_t n) {
    g_pool.reset();
    if (n > 1) g_pool = std::make_unique<ThreadPool>(n);
}

size_t num_threads() { return g_pool ? g_pool->size() : 1; }

// REVIEW(simd): SIMD = "single instruction, multiple data". A NEON register
// holds 4 floats, and vfmaq_f32 multiplies 4 pairs and adds them to 4 running
// sums in ONE instruction. Four independent accumulators (16 floats per
// iteration) also let the CPU overlap instructions instead of waiting for
// each add to finish before the next can start. The compiler will not do this
// by itself: it changes the order of the additions, so the result differs in
// the last bits, and C++ forbids that without permission (-ffast-math).
// That is fine here: the result is still well within the reference tolerance.
float dot(const float* a, const float* b, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += a[i] * b[i];  // leftover elements (and the non-ARM path)
    return sum;
}

// REVIEW(linear): A linear layer is one dot product per output number: output
// j of a token is the dot product of that token's vector with row j of W.
// Cost is rows * out_features * in_features multiply-adds, and that product is
// the whole model's running time. This version is the simplest correct one.
// Later optimizations (threads, SIMD, GPU) all target this loop.
//
// REVIEW(parallel-linear): The work is split by OUTPUT feature: each thread
// owns a range of j and computes those outputs for every row. Threads never
// write the same memory, so no locks are needed inside the loop, and each
// thread reads only its own slice of W. Splitting by row (token) instead
// would give nothing to parallelize during decode, where there is one row.
Matrix linear(const Matrix& x, const float* W, size_t out_features) {
    const size_t in_features = x.cols;
    Matrix y(x.rows, out_features);
    auto work = [&](size_t j_begin, size_t j_end) {
        for (size_t r = 0; r < x.rows; ++r) {
            const float* in = x.row(r);
            float* out = y.row(r);
            for (size_t j = j_begin; j < j_end; ++j)
                out[j] = dot(in, W + j * in_features, in_features);
        }
    };
    if (g_pool) g_pool->parallel_for(out_features, work);
    else work(0, out_features);
    return y;
}

Matrix rmsnorm(const Matrix& x, const float* weight, float eps) {
    Matrix y(x.rows, x.cols);
    for (size_t r = 0; r < x.rows; ++r) {
        const float* in = x.row(r);
        float* out = y.row(r);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < x.cols; ++i) sum_sq += in[i] * in[i];
        const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(x.cols) + eps);
        for (size_t i = 0; i < x.cols; ++i) out[i] = in[i] * scale * weight[i];
    }
    return y;
}

// REVIEW(softmax): Subtracting the maximum first does not change the result
// (it cancels in the ratio) but keeps exp() from overflowing to infinity when
// a score is large.
void softmax(float* x, size_t n) {
    float max = x[0];
    for (size_t i = 1; i < n; ++i) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    for (size_t i = 0; i < n; ++i) x[i] /= sum;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// REVIEW(rope): The model has no other source of word order. RoPE pairs up
// element i with element i + head_dim/2 and rotates each pair by an angle of
// pos * inv_freq[i]. Low i rotates fast, high i slowly, like clock hands.
// Because both the query and the key are rotated, their dot product ends up
// depending on the DIFFERENCE of their positions, which is what attention
// needs: "how far back is this token?"
void apply_rope(float* vec, size_t head_dim, size_t pos, const float* inv_freq) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * inv_freq[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float a = vec[i];
        const float b = vec[i + half];
        vec[i] = a * c - b * s;
        vec[i + half] = b * c + a * s;
    }
}

}  // namespace engine

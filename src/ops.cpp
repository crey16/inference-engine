#include "ops.h"

#include <cmath>

namespace engine {

float dot(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// REVIEW(linear): A linear layer is one dot product per output number: output
// j of a token is the dot product of that token's vector with row j of W.
// Cost is rows * out_features * in_features multiply-adds, and that product is
// the whole model's running time. This version is the simplest correct one.
// Later optimizations (threads, SIMD, GPU) all target this loop.
Matrix linear(const Matrix& x, const float* W, size_t out_features) {
    const size_t in_features = x.cols;
    Matrix y(x.rows, out_features);
    for (size_t r = 0; r < x.rows; ++r) {
        const float* in = x.row(r);
        float* out = y.row(r);
        for (size_t j = 0; j < out_features; ++j) {
            out[j] = dot(in, W + j * in_features, in_features);
        }
    }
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

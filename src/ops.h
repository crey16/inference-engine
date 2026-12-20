// The math operations of the forward pass, on the CPU.
//
// Everything expensive in the engine goes through these few functions. That is
// deliberate: a faster CPU version, or a CUDA version, replaces this file's
// implementations without touching model.cpp.
#pragma once

#include <cstddef>

#include "tensor.h"

namespace engine {

// Number of threads the ops may use (including the caller). Default 1.
// Results are identical for any thread count: each output value is computed
// by exactly one thread, in the same order.
void set_num_threads(size_t n);
size_t num_threads();

// y = x * W^T. `W` is [out_features, x.cols], row-major (Hugging Face layout).
// Returns [x.rows, out_features]. This is where almost all the time goes.
Matrix linear(const Matrix& x, const float* W, size_t out_features);

// Root-mean-square normalization, applied to each row independently:
//   y = x / sqrt(mean(x^2) + eps) * weight
Matrix rmsnorm(const Matrix& x, const float* weight, float eps);

// In-place softmax over x[0..n).
void softmax(float* x, size_t n);

// SiLU activation: x * sigmoid(x).
float silu(float x);

// Rotary position embedding, in place, on one head's vector of length
// `head_dim` at token position `pos`. `inv_freq` has head_dim / 2 entries.
void apply_rope(float* vec, size_t head_dim, size_t pos, const float* inv_freq);

// Sum of a[i] * b[i].
float dot(const float* a, const float* b, size_t n);

}  // namespace engine

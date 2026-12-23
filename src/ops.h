// The math operations of the forward pass, on the CPU.
//
// Everything expensive in the engine goes through these few functions. That is
// deliberate: a faster CPU version, or a CUDA version, replaces this file's
// implementations without touching model.cpp.
#pragma once

#include <cstddef>
#include <functional>

#include "tensor.h"
#include "weights.h"

namespace engine {

// Number of threads the ops may use (including the caller). Default 1.
// Results are identical for any thread count: each output value is computed
// by exactly one thread, in the same order.
void set_num_threads(size_t n);
size_t num_threads();

// Runs fn(begin, end) over chunks of [0, n) on the thread pool (or inline with
// one thread). Each index must be handled independently of the others.
void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn);

// A weight matrix in the file, float32 or float16. Non-owning.
struct WeightRef {
    const void* data = nullptr;
    DType dtype = DType::F32;
    WeightRef() = default;
    WeightRef(const float* p) : data(p), dtype(DType::F32) {}  // NOLINT: implicit on purpose
    WeightRef(const uint16_t* p) : data(p), dtype(DType::F16) {}
    WeightRef(const BlockQ8_0* p) : data(p), dtype(DType::Q8_0) {}
    WeightRef(const BlockQ4_0* p) : data(p), dtype(DType::Q4_0) {}
    const float* f32() const { return static_cast<const float*>(data); }
    const uint16_t* f16() const { return static_cast<const uint16_t*>(data); }
    const BlockQ8_0* q8_0() const { return static_cast<const BlockQ8_0*>(data); }
    const BlockQ4_0* q4_0() const { return static_cast<const BlockQ4_0*>(data); }
};

// y = x * W^T. `W` is [out_features, x.cols], row-major (Hugging Face layout).
// Returns [x.rows, out_features]. This is where almost all the time goes.
// Float16 weights are converted to float32 as they are read; sums are float32.
Matrix linear(const Matrix& x, WeightRef W, size_t out_features);

// Copies row `row` of a [rows, n] weight matrix into out[0..n) as float32.
void weight_row(WeightRef W, size_t row, size_t n, float* out);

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

// Same, with b in float16 (raw bits).
float dot_f16(const float* a, const uint16_t* b, size_t n);

// Half-precision bits to float32, and float32 to the nearest half (ties to
// even), done in software so the result is the same on every CPU.
float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// Quantizes n floats (n a multiple of 32) into n/32 Q8_0 blocks, with
// llama.cpp's rule: d = max|x| / 127, q = round(x / d) (halves away from zero).
void quantize_row_q8_0(const float* x, size_t n, BlockQ8_0* out);

// Sum over blocks of d_a * d_b * (integer dot product of the 32 values).
float dot_q8_0(const BlockQ8_0* a, const BlockQ8_0* b, size_t n_blocks);

// llama.cpp's Q4_0 rule: d = (the value with the largest |x|) / -8,
// stored v = min(15, trunc(x / d + 8.5)). Used by the tests (model files are
// quantized in Python, by the same rule).
void quantize_row_q4_0(const float* x, size_t n, BlockQ4_0* out);
// Same as dot_q8_0, with 4-bit weights: x is the quantized input.
float dot_q4_0(const BlockQ8_0* x, const BlockQ4_0* w, size_t n_blocks);

}  // namespace engine

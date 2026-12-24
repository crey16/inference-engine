// Launch functions for the GPU kernels. All pointers are GPU addresses, all
// launches are queued on `stream` and return before the work is done.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace engine::cuda {

// Turns a CUDA error code into an exception that says what failed.
void check(cudaError_t err, const char* what);

template <typename WT>  // WT: float, or uint16_t for float16 bits
void embed(const WT* W, const int32_t* ids, float* out, int rows, int cols, cudaStream_t stream);
void add(float* a, const float* b, size_t n, cudaStream_t stream);
void silu_mul(float* gate, const float* up, size_t n, cudaStream_t stream);
void rmsnorm(const float* x, const float* weight, float* y, int rows, int cols, float eps,
             cudaStream_t stream);
// y[rows, out] = x[rows, in] * W[out, in]^T
template <typename WT>
void linear(const float* x, const WT* W, float* y, int rows, int in, int out, cudaStream_t stream);
void rope(float* x, const int32_t* positions, const float* inv_freq, int rows, int cols,
          int head_dim, cudaStream_t stream);

struct AttentionArgs {
    const float* q;  // [n, n_heads * head_dim]: this span's rows
    const float* k;  // [start + n, n_kv_heads * head_dim]
    const float* v;
    float* out;      // [n, n_heads * head_dim]
    int n, start, n_heads, n_kv_heads, head_dim;
};
void attention(const AttentionArgs& args, cudaStream_t stream);

}  // namespace engine::cuda

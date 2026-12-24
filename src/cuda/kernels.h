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
// The same product for many tokens (prefill) with float16 weights, on the
// tensor cores. Needs in and out to be multiples of 16, and scratch memory.
size_t tensor_core_scratch_bytes(int rows, int in);
void linear_tensor_cores(const float* x, const uint16_t* W, float* y, void* scratch, int rows,
                         int in, int out, cudaStream_t stream);
void rope(float* x, const int32_t* positions, const float* inv_freq, int rows, int cols,
          int head_dim, cudaStream_t stream);

// One sequence's KV cache for one layer, as the kernels see it.
struct CachePtr {
    float* k;  // [capacity, kv_dim]
    float* v;
};

// Which tokens are in a step. Everything here is read from GPU memory while
// the kernels run, so a recorded step can be replayed with new contents.
struct StepPtrs {
    const int32_t* ids;        // [rows]
    const int32_t* positions;  // [rows]
    const int32_t* item;       // [rows]: which sequence the row belongs to
    const CachePtr* caches;    // [layers * items]
};

struct AttentionArgs {
    const float* q;           // [rows, n_heads * head_dim]
    const float* k;           // [rows, n_kv_heads * head_dim]: the new keys and values
    const float* v;
    float* out;               // [rows, n_heads * head_dim]
    const int32_t* positions; // [rows]
    const int32_t* item;      // [rows]
    const CachePtr* caches;   // [items]: this layer's
    int rows, n_heads, n_kv_heads, head_dim;
};
// Stores k and v in the caches, then attends. Works for contexts of up to
// `max_context` tokens (it sets how much shared memory each block gets).
void attention(const AttentionArgs& args, int max_context, cudaStream_t stream);

}  // namespace engine::cuda

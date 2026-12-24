// Where the math runs: the interface between the model and a device.
//
// model.cpp describes WHAT a transformer computes, as a sequence of the
// operations below. A Backend decides WHERE and HOW: CpuBackend calls the
// functions in ops.h, CudaBackend (src/cuda/) launches GPU kernels. See
// docs/backend.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ops.h"
#include "tensor.h"
#include "weights.h"

namespace engine {

// REVIEW(device-memory): A GPU has its own memory, and the CPU cannot read it:
// `data` of a CUDA tensor is an address on the GPU, and using it in ordinary
// C++ code crashes. So a Tensor is only a shape plus a handle, and everything
// that touches the numbers goes through the Backend that made it. upload()
// and download() are the only ways across.
//
// REVIEW(shared-ptr): `storage` keeps the memory alive. Copying a Tensor
// copies the handle, not the numbers (both then refer to the same memory),
// and the memory is released when the last handle disappears.
struct Tensor {
    size_t rows = 0;
    size_t cols = 0;
    float* data = nullptr;          // row-major, in the backend's memory
    std::shared_ptr<void> storage;  // owns `data`
    size_t size() const { return rows * cols; }
};

// A weight matrix placed in a backend's memory.
struct Weight {
    WeightRef ref;                  // where it is and its dtype
    std::shared_ptr<void> storage;  // owns the copy; null if it still points into the file
};

// One sequence's part of an attention call: rows [row, row + n) of q belong to
// it, at positions start, start + 1, ...; k and v are its cache for this layer
// (already holding those positions).
struct AttentionSpan {
    size_t row;
    size_t n;
    size_t start;
    const Tensor* k;
    const Tensor* v;
};

struct AttentionShape {
    size_t n_heads;
    size_t n_kv_heads;
    size_t head_dim;
};

// REVIEW(virtual-interface): Every function is "pure virtual" (= 0): Backend
// only promises that they exist. The model holds a Backend pointer, and each
// call is looked up at run time in the object's table of functions. That
// lookup costs a few nanoseconds, nothing next to a matrix multiply, which is
// why the interface sits at the level of whole operations and not of single
// multiplications.
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string name() const = 0;

    // --- memory ---
    // A new tensor. Its contents are unspecified: write before reading.
    virtual Tensor alloc(size_t rows, size_t cols) = 0;
    virtual Tensor upload(const float* src, size_t rows, size_t cols) = 0;
    // Waits until everything queued so far is finished, then copies out.
    virtual Matrix download(const Tensor& t) = 0;
    // Copies n rows of src, from src_row, to dst, from dst_row (same cols).
    virtual void copy_rows(const Tensor& src, size_t src_row, Tensor& dst, size_t dst_row,
                           size_t n) = 0;
    // Makes a [rows, cols] weight matrix usable by this backend.
    virtual Weight place(WeightRef W, size_t rows, size_t cols) = 0;

    // --- the operations of the forward pass (see ops.h for the math) ---
    virtual Tensor embed(const Weight& W, const std::vector<int32_t>& ids, size_t cols) = 0;
    virtual void add(Tensor& a, const Tensor& b) = 0;            // a += b
    virtual void silu_mul(Tensor& gate, const Tensor& up) = 0;   // gate = silu(gate) * up
    virtual Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) = 0;
    virtual Tensor linear(const Tensor& x, const Weight& W, size_t out_features) = 0;
    // Rotates each head of each row in place; positions[r] is row r's position.
    // inv_freq is a [1, head_dim / 2] tensor; x.cols is a multiple of head_dim.
    virtual void rope(Tensor& x, size_t head_dim, const std::vector<int32_t>& positions,
                      const Tensor& inv_freq) = 0;
    // Causal grouped-query attention of q over each span's cache, all heads.
    virtual Tensor attention(const Tensor& q, const std::vector<AttentionSpan>& spans,
                             const AttentionShape& shape) = 0;
};

// The CPU backend. One shared instance: it has no state of its own.
std::shared_ptr<Backend> cpu_backend();

// "cpu" or "cuda". Throws std::runtime_error for an unknown name, for "cuda"
// in a build without ENGINE_CUDA, or if there is no usable GPU.
std::shared_ptr<Backend> make_backend(const std::string& name);
// Whether this program was built with the CUDA backend.
bool built_with_cuda();

}  // namespace engine

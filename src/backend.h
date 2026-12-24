// Where the math runs: the interface between the model and a device.
//
// model.cpp describes WHAT a transformer computes, as a sequence of the
// operations below. A Backend decides WHERE and HOW: CpuBackend calls the
// functions in ops.h, CudaBackend (src/cuda/) launches GPU kernels. See
// docs/backend.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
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

// Everything about one forward pass that is not a number computed in it: which
// tokens, at which positions, and whose KV cache. Rows are the new tokens of
// all sequences, one sequence after the other.
struct StepInputs {
    struct Item {      // one sequence
        size_t row;    // its first row
        size_t n;      // how many new tokens it has
        size_t start;  // position of the first one = tokens already in its cache
    };
    struct Cache { Tensor k, v; };  // [capacity, kv_dim]
    std::vector<Item> items;
    std::vector<int32_t> ids;        // per row
    std::vector<int32_t> positions;  // per row
    std::vector<Cache> caches;       // caches[layer * items.size() + item]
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

    // --- running a step ---
    // Runs `body`, which computes one forward pass with the operations below,
    // and returns its result. `body` must do the same operations, on tensors of
    // the same shapes, whenever it is called with the same `recordings` and the
    // same number of single-token items; only what is in `in` may differ. The
    // CUDA backend uses that to record a step once and replay it.
    // `recordings` belongs to one model (new_recordings()); null = never record.
    virtual Matrix run_step(const StepInputs& in, void* recordings,
                            const std::function<Tensor()>& body) {
        (void)in, (void)recordings;
        return download(body());
    }
    virtual std::shared_ptr<void> new_recordings() { return nullptr; }

    // --- the operations of the forward pass (see ops.h for the math) ---
    // One row per id in `in`: that row of W.
    virtual Tensor embed(const Weight& W, const StepInputs& in, size_t cols) = 0;
    virtual void add(Tensor& a, const Tensor& b) = 0;            // a += b
    virtual void silu_mul(Tensor& gate, const Tensor& up) = 0;   // gate = silu(gate) * up
    virtual Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) = 0;
    virtual Tensor linear(const Tensor& x, const Weight& W, size_t out_features) = 0;
    // Rotates each head of each row in place, by the row's position.
    // inv_freq is a [1, head_dim / 2] tensor; x.cols is a multiple of head_dim.
    virtual void rope(Tensor& x, size_t head_dim, const StepInputs& in, const Tensor& inv_freq) = 0;
    // Stores the new keys and values (one row per new token) in each item's
    // cache for this layer, then runs causal grouped-query attention of q over
    // those caches, all heads.
    virtual Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const StepInputs& in, size_t layer, const AttentionShape& shape) = 0;
};

// The CPU backend. One shared instance: it has no state of its own.
std::shared_ptr<Backend> cpu_backend();

// "cpu" or "cuda". Throws std::runtime_error for an unknown name, for "cuda"
// in a build without ENGINE_CUDA, or if there is no usable GPU.
std::shared_ptr<Backend> make_backend(const std::string& name);
// Whether this program was built with the CUDA backend.
bool built_with_cuda();

}  // namespace engine

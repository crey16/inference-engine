# Backends: where the math runs

`model.cpp` says what a transformer computes. A `Backend` (`src/backend.h`) decides where:

```
Model / KVCache  ->  Backend  ->  CpuBackend   (src/backend.cpp, wraps src/ops.h)
                              ->  CudaBackend  (src/cuda/, built with -DENGINE_CUDA=ON)
```

## Design
- **`Tensor` is a handle**: a shape, an address in the backend's memory, and an owner that
  frees it. Only `upload` and `download` move numbers between CPU code and a backend.
- **Whole operations, not small ones.** The interface has the steps the model is made of
  (`embed`, `add`, `silu_mul`, `rmsnorm`, `linear`, `rope`, `attention`) plus memory copies.
  Attention is one operation so that a GPU can run it as one kernel.
- **The KV cache belongs to a backend.** Its keys and values stay in that backend's memory, so
  during generation only token ids go in and logits come out.
- **Weights are "placed" once.** The CPU keeps pointing into the mapped file; a GPU backend
  copies each matrix to its own memory when the model loads.
- **Only the last row is normalized and projected** when the caller wants only the last
  position's logits.

- **A step's inputs travel together.** `StepInputs` holds everything that differs from step to
  step: token ids, positions, and which cache belongs to which sequence. The model describes a
  forward pass as a function and hands it to `run_step`. The CPU simply calls it. The CUDA
  backend may record its kernels once and replay the recording later (`docs/cuda.md`), which
  only works because nothing step-specific is hidden inside the function.

## The CPU path did not change
On the CPU a `Tensor` owns a `Matrix`, so the old functions run on the old data without
copies. Checked by hashing the exact bits of logits and hidden states (whole prompts, pieces,
batches, copied caches; 1 and 6 threads; float32, float16, 8-bit and 4-bit) before and after
the change: identical.

## Use
`--device cpu|cuda` on the command line; `Engine(dir, make_backend("cuda"))` in code.

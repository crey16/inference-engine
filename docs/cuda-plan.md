# CUDA backend plan (milestone 12)

Written on the Mac before any GPU work; the GPU work itself happens on the desktop
(`docs/desktop-setup.md`). Rules as for the CPU: correct first, then fast; every kernel is
tested against the CPU version before it is used; no external math library in the engine
(cuBLAS is allowed only as a benchmark comparison, like Apple Accelerate).

## What is already done for it
- **Float16 weights** with a verified converter and PyTorch references (`docs/float16.md`).
  The GPU will use exactly these files.
- **`WeightRef`**: the model no longer assumes weights are CPU float arrays.
- **Reference data for every model**: `engine verify` works unchanged on the GPU path.
- **The library API** keeps per-request state together, so moving the KV cache to the GPU
  is a change inside `Engine::generate`/`Model`, not in callers.

## Design
**Where data lives.** Weights are uploaded once when the model loads (3.4 GB for 1.7B
float16). Activations and the KV cache stay on the GPU for the whole forward pass. Only token
ids go in and the final logits (49,152 floats = 196 KB) come back, once per token, for sampling
and constraints on the CPU. Copying activations back and forth between ops would cost more than
the math.

**The seam.** A `Backend` interface built together with the first kernel, so both sides are
tested from the start. Roughly: allocate/upload/download device buffers, and the ops the model
needs (`linear`, `rmsnorm`, `rope`, attention over the cache, `silu_mul`, `add`, embedding
lookup). `CpuBackend` wraps today's functions; `CudaBackend` launches kernels. The model code
calls the backend instead of `ops.h` directly. Built behind a CMake option (`ENGINE_CUDA`, off by
default) so the Mac build is unaffected.

**Kernels, in order** (each with a test against the CPU op on random inputs):
1. Embedding lookup, `add`, `silu_mul`: simple elementwise kernels; learn launch
   configuration and testing.
2. `rmsnorm`: one block per row, a parallel reduction in shared memory.
3. `linear` for one token (matrix-vector, decode): one warp per output row, float16 weights,
   float32 sums, coalesced reads. This kernel decides decode speed; target a large fraction of
   448 GB/s.
4. `rope` on q and k.
5. Attention for decode: one block per head, scores over the cached keys, softmax, weighted sum
   of values. Grouped-query attention as on the CPU.
6. `linear` for many tokens (prefill): a tiled matrix multiply using shared memory, later
   tensor cores (`mma`/WMMA, float16 inputs, float32 accumulate).
7. Whole-model verify on the GPU, then benchmarks.

**Verification.** Op tests: GPU result versus CPU result, tolerance about 1e-4 relative (order
of summation differs). Model: `engine verify` on the float16 models with the same 1e-2 logit
tolerance and greedy token match. Constrained output and chat tests must still pass.

**Benchmarks.** Prefill and decode against llama.cpp CUDA with float16 weights, and decode as a
fraction of the 448 GB/s bandwidth ceiling (about 130 tokens/s for 1.7B).

## Concepts to learn on the way (each gets REVIEW markers and a review sheet)
Threads, blocks and warps; memory coalescing; shared memory; reductions; occupancy; kernel
launch overhead (and CUDA graphs to remove it); tensor cores; profiling with Nsight.

## Open questions to settle on the desktop
- Keep the CPU sampler (logits copied back each token) or sample on the GPU. Start with the
  CPU sampler: 196 KB per token is small next to 3.4 GB of weight reads.
- Whether prefill uses a separate kernel path from decode (likely yes).

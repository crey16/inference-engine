# Review 18: tensor cores and recorded steps

Read `docs/cuda.md`, `split_kernel` and `tensor_core_kernel` in `src/cuda/kernels.cu`, and
`Recording`, `run_step` and `record` in `src/cuda/cuda_backend.cpp`. Markers:
`REVIEW(tensor-cores)`, `(split-float)`, `(tiled-matmul)`, `(packed-tiles)`, `(truncated-sums)`, `(load-ahead)`, `(register-arrays)`, `(memory-latency)`,
`(cuda-graphs)`, `(nan-compare)`.

## What to understand
1. **What a tensor core does** and what its input and sum types are.
2. **`hi + lo`.** Split 1.0004883 by hand. Why is `x - hi` exact? Why scale by a power of two and
   not by the row's maximum itself?
3. **Biased and unbiased rounding.** Why errors that always point the same way grow with the number
   of terms n, but errors in both directions only with about sqrt(n).
4. **Prefill versus decode.** Why decode is limited by memory bandwidth and prefill by arithmetic;
   how many times each weight is used per read in both kernels.
5. **Loading ahead.** Why copying weights to shared memory was slower at first, and what requesting
   the next stage early changes. Why arrays need constant indexes to stay in registers.
6. **Launch overhead.** Why it hurts the small model more than the large one.
7. **What a CUDA graph freezes** (arguments, addresses) and how changing ids and positions get in.
8. **Why a recording needs its own memory pool.** Describe the bug that would appear without it.

## Questions an interviewer could ask
- You found an accuracy problem that the end-to-end test did not show. How, and why did it matter?
- How would you make prefill faster still? (Drop the `lo` part, 8-bit weights, attention on the
  tensor cores.)
- Why is a recording keyed by batch size?
- What would change for a second GPU?

## Things to try
- Drop the `lo` multiplication: how much faster is prefill, and does `verify` still pass?
- Sum everything inside the tensor core again and plot the error against the number of inputs.
- Turn recording off (pass `nullptr` in `Model::run`) and compare decode on 135M and 1.7B.

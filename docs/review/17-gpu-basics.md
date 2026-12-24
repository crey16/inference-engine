# Review 17: backends and GPU basics

Read `docs/backend.md`, `src/backend.h`, then the first half of `src/cuda/kernels.cu` (up to the
tensor-core section) and `attention_kernel`. Markers: `REVIEW(device-memory)`, `(shared-ptr)`,
`(virtual-interface)`, `(deep-copy)`, `(cpu-tensor)`, `(cuda-build)`, `(gpu-threads)`, `(launch)`,
`(warp-reduction)`, `(shared-memory)`, `(coalescing)`, `(gpu-attention)`, `(memory-pool)`,
`(pool-safety)`, `(async)`.

## What to understand
1. **Thread, warp, block, grid.** What each one is, which can share memory, which can wait for
   each other, and why blocks must be independent.
2. **Three kinds of memory:** registers (per thread), shared memory (per block, small, fast),
   global memory (8 GB, slow). Which data lives where in `attention_kernel`, and why.
3. **Coalescing.** Why one warp works on one output row in `matvec_kernel`. What would happen if
   each lane took a different row.
4. **Reductions.** How 5 shuffles add 32 numbers, and why the sum is *more* accurate than a loop.
5. **`__syncthreads()`.** What goes wrong in `block_reduce` without each of the three calls.
6. **Asynchronous launches.** What the CPU is doing while kernels run; why only `download` waits;
   why timing a launch measures nothing useful.
7. **The memory pool and one stream.** Why memory can be handed out again before the kernels
   using it have finished.
8. **The seam.** Why the interface has whole operations and not multiplications, and why the KV
   cache had to move behind it.

## Questions an interviewer could ask
- Decode speed on a GPU is limited by what? How would you estimate the maximum for a model?
- What is the difference between a warp and a block?
- Your GPU and CPU results differ in the last digits. How do you know it is not a bug?
- Why is attention one kernel here and not three?
- What happens if a kernel has an `if` that only half the lanes take?

## Things to try
- Remove the last `__syncthreads()` in `block_reduce` and run the tests several times.
- Make each lane of `matvec_kernel` read a different row and measure GB/s.
- Print how many launches one forward pass makes.

# Review 07: threads and SIMD

Read `docs/cpu-performance.md` and the 2026-12-20 tables in `docs/benchmarks.md`, then
`src/thread_pool.*`, `linear()` and `dot()` in `src/ops.cpp`. Search for `REVIEW(` (nine
new spots, most in `src/thread_pool.*`).

## What to understand
1. **Threads versus a thread pool**, and why the pool matters at 210 calls per token.
2. **Mutex and condition variable:** what each does in `wait_for_job`, and what a data race
   is. What ThreadSanitizer checks.
2b. **Spin-waiting versus sleeping:** the trade-off (latency versus wasted CPU), why it
   helped decode so much, and why it made results erratic until chunk claiming.
2c. **Atomics and memory order:** acquire/release "publishing" a job, compare-and-swap for
   claiming a chunk, and why the job number, chunk count and next chunk share one atomic.
2d. **The lost-wakeup problem** and how the sleeper count prevents it.
3. **Why splitting by output feature** needs no locks and keeps results bit-identical.
4. **SIMD:** what a 128-bit NEON register holds, what `vfmaq_f32` does, and why four
   accumulators are faster than one.
5. **Why the compiler did not vectorize the loop itself** (float addition is not
   associative).
6. **Compute-bound versus memory-bound:** why prefill scales with threads and decode does
   not. Roofline intuition: operations per byte loaded.
7. **Reading a benchmark honestly:** noise, medians, the 27.6 tokens/s outlier.

## Questions an interviewer could ask
- How does your thread pool work? What happens if a worker throws?
- Why does busy-waiting make decode faster? When would it make things worse?
- What is a lost wakeup, and how does your pool avoid it?
- Explain acquire and release ordering using your `parallel_for` as the example.
- Your decode beats llama.cpp's float32 decode. What exactly is being compared, and what
  would change with quantized weights?
- Why do more threads not make decode faster? What would?
- What is arithmetic intensity, and what is it for a matrix-vector product versus a
  matrix-matrix product?
- How many bytes are read per generated token for this model? What is the memory bandwidth
  of your machine, and how close are you?
- Why are efficiency cores excluded by default? Why does prefill still gain from them?
- How would this change on an x86 machine (AVX2, AVX-512)? On a GPU?

## Try it
- `./build/engine bench models/smollm2-135m --threads 1`, then 2, 4, 6, 8, 12. Plot prefill
  and decode against threads. Where does each stop improving?
- Remove the `#if defined(__ARM_NEON)` block's body (so the scalar loop runs) and re-run the
  bench with 1 thread. How much did SIMD give?
- Build with `-DCMAKE_CXX_FLAGS="-fsanitize=thread -g -O1"` into `build-tsan`, run the
  thread tests, and read what ThreadSanitizer would report if you removed the mutex in
  `worker_loop`.

# CPU performance: threads and SIMD (design doc 07)

## Goal
Make the forward pass fast on the CPU without changing results beyond float rounding.
Almost all time is in `linear()` (one dot product per weight row per token), so both
optimizations target it.

## Threads
- **A persistent pool** (`src/thread_pool.*`). A decode step calls `linear` about 210 times
  (7 matrix multiplies x 30 layers), so threads are created once and reused. The calling
  thread does a share of the work.
- **Spin, then sleep** (added 2026-12-21). Between jobs a worker busy-waits on an atomic for
  up to 200 microseconds before sleeping on a condition variable. Waking a sleeping thread
  costs several microseconds, which at 210 hand-offs per token was a large part of decode
  time. During generation the next job arrives within microseconds, so workers rarely sleep;
  when generation stops they do, so an idle engine uses no CPU. A sleeper count, checked
  after the job is published (both sequentially consistent), guarantees no wake-up is lost.
- **Dynamic chunk claiming** (added 2026-12-21). Each job is cut into 4 chunks per thread,
  and threads claim the next chunk with a compare-and-swap until none are left. With one
  fixed chunk per thread, a thread the OS paused made all others wait: spinning made decode
  fast but erratic (112 to 241 tokens/s on repeated runs at 5 threads), and 8 threads was
  the worst setting. With claiming, repeated runs agree within a few percent and 8 threads
  is among the best. The job number, chunk count and next chunk share one 64-bit atomic, so
  a late worker can never claim a chunk of a job that has already been replaced.
- **Split by output feature.** Each thread computes a contiguous range of outputs for every
  token. No two threads write the same memory, so there are no locks in the inner loop.
  Splitting by token would leave nothing to split during decode (one token).
- **Deterministic.** Each output is still one dot product computed in the same order, so
  results are bit-identical for any thread count (tested with `EXPECT_EQ`, not a tolerance).
- **Default = performance cores** (`hw.perflevel0.physicalcpu` on macOS). Work is split into
  equal chunks, so every thread waits for the slowest; Apple's efficiency cores are slower
  and would hold the others back. `--threads N` overrides.
- **Checked with ThreadSanitizer** (`-fsanitize=thread`), which reports no data races in
  the pool or the threaded model tests.

## SIMD
- `dot()` uses ARM NEON: `vfmaq_f32` multiplies 4 pairs of floats and adds them to 4 sums
  in one instruction, and four independent accumulators (16 floats per iteration) keep the
  CPU's pipelines busy. Leftover elements use the scalar loop, which is also the fallback on
  other CPUs.
- The compiler does not do this alone at `-O3`, because it changes the order of float
  additions; that needs explicit code (or `-ffast-math`, which would also allow it
  everywhere else).
- Results change in the last bits: the largest logit difference from PyTorch went from
  1.3e-4 to 5.4e-4, far inside the 1e-2 tolerance, with all 32 greedy tokens still matching.

## Results
See `docs/benchmarks.md`. Prefill went from 22.6 to 788 tokens/s (35x) and decode from 18 to
139 tokens/s (7.7x), compared with the single-threaded scalar version.

## What limits decode now
Decode processes one token, so each weight is used once per token: 538 MB of float32 weights
read per token. At 258 tokens/s that is about 139 GB/s, roughly half the M4 Pro's advertised
273 GB/s memory bandwidth.

Before the spin-wait pool (2026-12-20), threads added little to decode (118 tokens/s on 1
thread, 139 on 6) because each of the ~210 hand-offs per token woke sleeping threads. With
spinning and chunk claiming, 6 threads reach 258 tokens/s.

Remaining options, in likely order of payoff:
1. **Smaller weights.** bfloat16 halves the bytes read per token, int8 quarters them.
   Decode is bandwidth-bound, so this is the biggest remaining lever.
2. **Fewer hand-offs.** Fuse the q/k/v and the gate/up multiplies (same input) into one
   parallel job each, cutting 210 hand-offs per token to about 150.
3. **Prefill:** reuse each weight row for several tokens while it is in cache (blocking),
   or a matrix-multiply kernel tuned for batches. llama.cpp with Apple Accelerate is still
   about 3x faster at prefill.

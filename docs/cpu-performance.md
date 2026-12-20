# CPU performance: threads and SIMD (design doc 07)

## Goal
Make the forward pass fast on the CPU without changing results beyond float rounding.
Almost all time is in `linear()` (one dot product per weight row per token), so both
optimizations target it.

## Threads
- **A persistent pool** (`src/thread_pool.*`). A decode step calls `linear` about 210 times
  (7 matrix multiplies x 30 layers), so threads are created once and woken with a
  condition variable for each call. The calling thread does a share of the work.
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
Decode processes one token, so each weight is used once per token: 538 MB of float32
weights read per token. At 139 tokens/s that is about 75 GB/s. Threads add little to decode
now (118 tokens/s on 1 thread, 139 on 6), for two reasons:
1. **Synchronization.** About 210 thread-pool hand-offs per token, each costing several
   microseconds to wake the workers and wait for them, against about 7 ms per token.
2. **Memory traffic.** Every token streams all weights from memory.

The usual next steps: smaller weights (bfloat16 or int8 halve or quarter the bytes read
per token), fewer hand-offs (fuse the q/k/v and gate/up multiplies, or let workers spin
briefly instead of sleeping), and for prefill, reuse each weight row for several tokens
while it is in cache.

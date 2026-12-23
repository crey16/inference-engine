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
3. ~~**Prefill:** reuse each weight row for several tokens while it is in cache.~~ Done
   2026-12-23, see below. (Float16 weights, option 1, also done: `docs/float16.md`.)

## Register blocking for prefill (2026-12-23)
**Problem.** Prefill did one dot product per output: every multiply-add loaded one token
vector and one weight vector. Loads, not arithmetic, set the speed: about 190 GFLOP/s on the
1.7B model, a quarter of what 6 performance cores can do.

**Fix.** Compute a small tile of outputs at once: 2 tokens x 2 output features. Each loaded
token vector is used for 2 outputs and each weight vector for 2 tokens, so there are half as
many loads per multiply-add. The loop keeps a 2-row slice of the weights in the fastest cache
while every token of the prompt passes over it.

**Constraint: exactly the same sums.** Each output in a tile is summed in exactly `dot()`'s
order (four accumulators over 16 inputs, then the 4-wide tail, then a fixed horizontal add).
So results are bit-identical to before, to decode (one token = one dot product per output),
and across batch sizes and thread counts. The test `CacheInPiecesMatchesWholeSequence` was
tightened from "within 1e-5" to exact equality, and `LinearTiles.EveryOutputEqualsDotExactly`
checks every tile and edge shape for float32 and float16 weights.

**What was measured on the way** (6 threads, 64-token prompt; machine load 4-7, so differences
under ~10% are noise unless measured back to back):

| Variant | 1.7B f16 prefill | 1.7B f16 decode | Notes |
|---|---|---|---|
| Before (one dot per output) | 55 tokens/s | 40.5 | |
| 4x4 tiles, one accumulator per output | 128-137 | **25.0** | decode much slower |
| ... with 1x8 tiles for decode | 115 | 28.1 | still slow |
| ... with 1x1 tiles for decode (one chain) | 130 | 16.0 | slowest |
| **2x2 tiles in dot()'s order (kept)** | 101-113 | **44** | bit-identical |
| 3x2 / 2x3 tiles in dot()'s order | 100 / 95 | 44 / 39 | no better than 2x2 |
| 4x4 prefill + dot() decode, back to back with 2x2 | 116-119 vs 105-113 | same | 5-10% faster, not exact |

**Final numbers** (float32, one run, load 4-8; full table in `docs/benchmarks.md`): prefill
on 135M 176 -> 313 tokens/s at 1 thread and about 800 -> 1,171 at 6; on 1.7B 11.1 -> 20.9 at 1
thread and 58 -> 101 at 8. Against llama.cpp's own CPU kernels prefill is now 2.3-3.1x faster;
llama.cpp with Apple Accelerate remains about 2x faster on 135M and 2-3x on 1.7B (6-8 threads).

**What decode needs.** Decode is limited by memory traffic, and it was fastest with exactly
the old dot product: **four independent addition chains through one contiguous weight row**.
Reading several rows side by side (1x4, 1x8 tiles) gives the hardware prefetcher several
streams to follow and was slower; a single chain (1x1) cannot keep enough loads in flight and
was slowest. That is why each output keeps four accumulators, which in turn limits the tile
to 2x2 (4 outputs x 4 accumulators = 16 of the 32 NEON registers).

**Why not the faster 4x4 version.** It gained only 5-10% on prefill when measured back to back,
and it would make a token's numbers depend on whether it went through prefill or decode. The
exactness keeps the KV-cache and batching tests exact, which will matter again for the GPU and
for batching.

## Parallel attention (2026-12-23)
Attention ran on one thread while the other threads waited (seen with macOS `sample` on a
256-token prompt). Its heads are independent, so they are split across the pool; each value is
still computed by one thread in the same order, so results do not change. Gains grow with
prompt length: 1.7B Q8_0 with 256 prompt tokens went from 1.58 s to about 1.3 s to the first
token. Details in `docs/int8.md`.

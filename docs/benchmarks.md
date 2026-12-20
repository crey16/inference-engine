# Benchmarks

All numbers come from `engine bench`. Each uses one untimed warm-up run and reports the
median of 3 timed runs, unless noted. "Time to first token" is the prefill of the whole
prompt; "decode" is tokens per second after that, with greedy sampling.

## Machine
Apple M4 Pro (8 performance + 4 efficiency cores), 48 GB, macOS 15. Build: CMake Release
(`-O3`), Apple clang. Model: SmolLM2-135M, float32.

The machine was running other work during these measurements (load average 12 to 33), so
single numbers can be off by 10% or more; one 8-thread decode run measured 27.6 tokens/s
and 55.7 on two re-runs. Compare trends, and re-run before quoting a number.

## 2026-12-20: KV cache (single thread, scalar loops)
`./build/engine bench models/smollm2-135m --prompt 64 --gen 64 --compare`

| Version | Time to first token | Prefill | Decode |
|---|---|---|---|
| No cache (1 run) | 2,570 ms | 24.9 tokens/s | 0.23 tokens/s |
| KV cache | 2,569 ms | 24.9 tokens/s | **19.6 tokens/s** |

The cache does not change prefill (the prompt has to be processed once either way) and
makes decode 85x faster at this length. Prefill is no faster per token than decode, which
shows the matrix multiply itself is the bottleneck: one core, and a dot-product loop the
compiler cannot vectorize because float addition order must be preserved. That is the next
target.

## 2026-12-20: threads and NEON SIMD
`./build/engine bench models/smollm2-135m --threads N --runs 5` (64-token prompt, 64 new)

| Version | Threads | Time to first token | Prefill | Decode |
|---|---|---|---|---|
| Scalar | 1 | 2,830 ms | 22.6 tokens/s | 18.0 tokens/s |
| Scalar | 4 | 744 ms | 86.1 tokens/s | 56.5 tokens/s |
| Scalar | 6 | 511 ms | 125 tokens/s | 66.0 tokens/s |
| Scalar | 8 | 560 ms | 114 tokens/s | 55.7 tokens/s |
| NEON | 1 | 370 ms | 173 tokens/s | 118 tokens/s |
| NEON | 6 | **81 ms** | **788 tokens/s** | **139 tokens/s** |
| NEON | 8 | 71 ms | 899 tokens/s | 121 tokens/s |

From the first KV-cache version (scalar, 1 thread) to NEON with 6 threads: time to first
token 35x shorter, decode 7.7x faster. Prefill keeps scaling with threads; decode barely
does (see `docs/cpu-performance.md`, "What limits decode now").

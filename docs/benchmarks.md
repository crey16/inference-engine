# Benchmarks

All numbers come from `engine bench`. Each uses one untimed warm-up run and reports the
median of 3 timed runs, unless noted. "Time to first token" is the prefill of the whole
prompt; "decode" is tokens per second after that, with greedy sampling.

## Machine
Apple M4 Pro (8 performance + 4 efficiency cores), 48 GB, macOS 15. Build: CMake Release,
Apple clang. Model: SmolLM2-135M, float32.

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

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

## 2026-12-21: against llama.cpp (CPU)
llama.cpp 1.2.0 (build 13368, commit 7b923e6) from Homebrew, same model converted to a
float32 GGUF. Machine load average 2 to 5 (quieter than on 2026-12-20).

**Same output first.** With greedy decoding on the CPU, llama.cpp and this engine produce
byte-for-byte identical text for all three reference prompts (24 tokens each), so both
compute the same function and the timing comparison is fair.

**Matched settings:** CPU only (`-ngl 0 -dev none`), float32 weights, float32 KV cache
(`-ctk f32 -ctv f32`; llama.cpp defaults to float16), 64-token prompt, decode measured with
64 tokens of context (`-d 64`). llama-bench reports the mean of 5 runs; `engine bench` the
median of 5. Reproduce with `tools/bench_vs_llamacpp.sh [threads]`.

| Engine | Threads | Prefill (tokens/s) | Decode (tokens/s) |
|---|---|---|---|
| This engine | 1 | 176 to 182 | 124 to 130 |
| llama.cpp, plain CPU code | 1 | 103 | 54 to 71 |
| llama.cpp with Apple Accelerate | 1 | 1,293 | (same as above) |
| **This engine** | **6** | **749 to 789** | **136 to 138** |
| llama.cpp, plain CPU code | 6 | 369 to 464 | 181 to 195 |
| llama.cpp with Apple Accelerate | 6 | 1,765 to 2,787 | (same as above) |
| This engine | 8 | 853 | 121 |
| llama.cpp with Apple Accelerate | 8 | 2,839 | 132 |
| *llama.cpp on the M4 Pro GPU (Metal), for reference* | | *7,057* | *219* |

Ranges are the lowest and highest of repeated runs on 2026-12-21.

**Accelerate.** On the CPU, llama.cpp sends large matrix multiplies to Apple's Accelerate
library, which uses the chip's matrix coprocessor (AMX). It only does so for batches of at
least 32 tokens: with 6 threads, prefill measured 504 tokens/s at a micro-batch of 31 and
1,926 at 32. Running llama.cpp with `-ub 16` therefore shows its own CPU kernels ("plain
CPU code" above), though also with smaller batches than ours. Decode handles one token at a
time and never uses Accelerate. This engine uses no libraries by design.

**Reading the results.**
- **Decode, 6 threads:** about 71 to 75% of llama.cpp's speed (136 to 138 versus 181 to 195
  tokens/s). Decode is limited by memory traffic and thread hand-offs (see
  `docs/cpu-performance.md`); llama.cpp's thread pool spins instead of sleeping between
  operations, which is the likely difference.
- **Decode, 1 thread:** this engine is faster (about 125 versus 54 to 71 tokens/s). llama.cpp
  is tuned for compressed (quantized) weights, and its float32 path is less optimized.
- **Prefill:** faster than llama.cpp's own CPU kernels in this setup (749 to 789 versus 369 to
  464 tokens/s), but 2.3 to 3.6 times slower than llama.cpp with Accelerate.

## Making the GGUF
Homebrew installs llama.cpp's programs but not its converter. Use the converter from the
same commit as the installed build:

```sh
git clone --depth 1 --branch b13368 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
pip install --target /tmp/pylib sentencepiece   # the converter imports it even for BPE models
SNAP=$(python -c "from huggingface_hub import snapshot_download as s; print(s('HuggingFaceTB/SmolLM2-135M'))")
PYTHONPATH=/tmp/llama.cpp/gguf-py:/tmp/pylib python /tmp/llama.cpp/convert_hf_to_gguf.py "$SNAP" \
    --outtype f32 --outfile models/gguf/smollm2-135m-f32.gguf
```

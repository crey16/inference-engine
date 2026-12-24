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

## 2026-12-21: spin-wait thread pool with chunk claiming
Same settings as above, `tools/bench_vs_llamacpp.sh 1|6|8`, run back to back (load
average 5 to 8, so the machine was busier than earlier in the day).

| Threads | This engine prefill | This engine decode | llama.cpp plain CPU prefill | llama.cpp + Accelerate prefill | llama.cpp decode |
|---|---|---|---|---|---|
| 1 | 176 | **124** | 81 | 1,335 | 72 |
| 6 | 815 | **258** | 443 | 2,600 | 195 |
| 8 | **989** | **239** | 452 | 2,130 | 169 |

Thread sweep, two passes of `engine bench --runs 5` each (prefill / decode, tokens/s):

| Threads | Pass 1 | Pass 2 |
|---|---|---|
| 4 | 601 / 245 | 612 / 254 |
| 6 | 794 / 250 | 813 / 258 |
| 8 | 991 / 229 | 999 / 238 |
| 10 | 892 / 179 | 933 / 184 |
| 12 | 953 / 143 | 945 / 151 |

Decode went from 136 to 138 tokens/s (sleeping workers) to 250 to 258 at 6 threads, and is
now faster than llama.cpp's float32 CPU decode at every thread count tested: 1.7x at 1
thread, 1.3x at 6, 1.4x at 8. Prefill at 8
threads went from 853 to about 990. Above 8 threads (the efficiency cores) decode slows
down again; prefill does not, because chunk claiming lets the faster cores take more work.

An intermediate version (spinning, but one fixed chunk per thread) was fast but erratic: 5
threads measured 241 and then 112 tokens/s, and 8 threads 130 and 75. See
`docs/cpu-performance.md`.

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

## 2026-12-23: SmolLM2-1.7B-Instruct (CPU, against llama.cpp)
Same machine, llama.cpp build and settings as above; float32 GGUF made from the Hugging Face
model with `convert_hf_to_gguf.py --outtype f32`. Greedy output identical to llama.cpp on the
three reference prompts (24 tokens). Machine load average 8 to 17 (busy).
Reproduce: `tools/bench_vs_llamacpp.sh 8 models/gguf/smollm2-1.7b-instruct-f32.gguf models/smollm2-1.7b-instruct`.

| Threads | This engine prefill | This engine decode | llama.cpp prefill (plain CPU) | llama.cpp prefill (Accelerate) | llama.cpp decode |
|---|---|---|---|---|---|
| 1 | 11.1 | 9.95 | 7.7 | 270 | 6.8 |
| 6 | 49.0 | 24.7 | 38.3 | 307 | 22.3 |
| 8 | 58.1 | 25.3 | 40.3 | 188 | 22.2 |

Decode 1.1-1.5x llama.cpp; at 25 tokens/s the engine reads about 170 GB/s of weights
(63% of 273 GB/s peak), so decode is close to the memory-bandwidth limit for float32.
Time to first token for 64 prompt tokens: 1.1 s at 8 threads.

## 2026-12-23: float16 weights
Engine with float16 weight matrices (`tools/convert_model.py`), 6 threads, load average 4-5:

| Model | Float32 prefill / decode | Float16 prefill / decode |
|---|---|---|
| SmolLM2-135M | 765 / 245 | 875 / 337 |
| SmolLM2-1.7B-Instruct | 53.3 / 25.7 | 55.2 / 40.5 |

Against llama.cpp with float16 GGUFs (`convert_hf_to_gguf.py --outtype f16`; float32 KV
cache in both), load 6-11:

| Model | Threads | This engine prefill / decode | llama.cpp prefill plain / Accelerate | llama.cpp decode |
|---|---|---|---|---|
| 1.7B-Instruct | 6 | 48.4 / 35.0 | 19.3 / 124 | 15.9 |
| 1.7B-Instruct | 1 | 11.1 / 10.2 | 4.1 / 56.3 | 3.7 |
| 135M | 6 | 812 / 310 | 255 / 1005 | 136 |

llama.cpp's float16 CPU path is slower than its float32 one here; quantized formats are its
real CPU path, so these rows are not a headline. See `docs/float16.md`.

## 2026-12-23: register-blocked prefill (float32, against llama.cpp)
After the 2x2 tiled `linear` (`docs/cpu-performance.md`). One run of
`tools/bench_vs_llamacpp.sh` per row, machine load average 4-8.

| Model | Threads | This engine prefill / decode | llama.cpp prefill plain / Accelerate | llama.cpp decode |
|---|---|---|---|---|
| 135M | 1 | 313 / 119 | 101 / 1262 | 55.5 |
| 135M | 6 | 1171 / 230 | 433 / 2358 | 179 |
| 135M | 8 | 1270 / 221 | 404 / 2456 | 135 |
| 1.7B-Instruct | 1 | 20.9 / 9.28 | 7.6 / 254 | 6.7 |
| 1.7B-Instruct | 6 | 82.5 / 24.8 | 36.5 / 336 | 21.8 |
| 1.7B-Instruct | 8 | 101 / 23.7 | 35.5 / 207 | 21.0 |

Prefill before this change (same settings, earlier runs): 135M 176 (1 thread) and 815
(6 threads); 1.7B 11.1 (1), 49-53 (6), 58 (8). So prefill rose 1.4-1.8x on 135M and
1.7-1.9x on 1.7B, with decode and output unchanged.

## 2026-12-23: 8-bit weights (Q8_0) against llama.cpp Q8_0
Full table and discussion in `docs/int8.md`. At 6 threads: 1.7B decode 76.2 tokens/s versus
64.0 for llama.cpp, prefill 180 versus 401 (plain) / 416 (Accelerate); 135M decode 420 versus
445, prefill 1530 versus 2611 / 3785. GGUFs made locally with
`llama-quantize models/gguf/<model>-f32.gguf models/gguf/<model>-q8_0.gguf Q8_0`.

After the fixed Q8_0 block order and parallel attention (one run, 6 threads, load ~6): 1.7B
prefill 219 / decode 83.9 versus llama.cpp 389 plain, 442 Accelerate / 66.4; 135M prefill 1305 /
decode 429 versus 2675 / 3241 / 434.

## 2026-12-23: 4-bit weights (Q4_0) against llama.cpp Q4_0
Full table in `docs/int4.md` (one run each). 1.7B at 6 threads: prefill 177 / decode 98 versus
llama.cpp 417-422 / 104; at 8 threads decode 107 versus 98. 135M at 6 threads: prefill 831 /
decode 392 versus 2555-3644 / 467. GGUFs made locally with
`llama-quantize models/gguf/<model>-f32.gguf models/gguf/<model>-q4_0.gguf Q4_0`.

## 2026-12-23: 4x4 quantized prefill tiles
Side by side with the 2x2 build (details in `docs/int4.md`): 1.7B Q4_0 prefill +11-20%, Q8_0
about +5%, 135M Q8_0 +40% at 8 threads; decode unchanged. Noisy runs on a warm machine.

## 2026-12-24: CUDA backend against llama.cpp (RTX 3070)
Machine: RTX 3070 (8 GB), Ryzen 5 3600, Windows 10 with WSL2, CUDA 13.1. Results, kernel measurements and
discussion are in [`cuda.md`](cuda.md). For the GGUF files use the converter above with `--outtype f16`. Then:
```sh
tools/bench_cuda.sh models/smollm2-1.7b-instruct-f16 models/gguf/smollm2-1.7b-instruct-f16.gguf 512 128 3
```

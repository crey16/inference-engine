# inference-engine

An LLM inference engine written from scratch in C++17 and CUDA: about 6,300 lines, no ML
or math libraries. It loads Llama-architecture models ([SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
135M and 1.7B-Instruct), tokenizes text, and generates with a KV cache, a multithreaded SIMD
matrix multiply, temperature / top-k / top-p sampling, a chat format, and constrained output
(answer with exactly one of a list of choices).

On an Apple M4 Pro CPU it generates text **1.3-1.7x faster than llama.cpp** on SmolLM2-135M
and 1.1-1.5x faster on SmolLM2-1.7B (1, 6 and 8 threads, float32 weights), with
**byte-identical output**.

```
$ ./build/engine generate models/smollm2-135m "Once upon a time, in a small village by the sea," 40
Once upon a time, in a small village by the sea, lived a kind-hearted farmer named Mr. Thompson.
He had a beautiful garden filled with colorful flowers and delicious fruits. One day, he decided
to plant a new garden in his backyard.
[13 prompt tokens, 40 generated in 0.2 s, 224.45 tokens/s]
```

## Results

SmolLM2-135M, float32, CPU only, Apple M4 Pro. 64-token prompt, then 64 generated tokens.
Prefill = prompt processing, decode = generation, both in tokens per second.

| | Threads | Prefill | Decode |
|---|---|---|---|
| **This engine** | 6 | **1,171** | **230** |
| llama.cpp 1.2.0, same settings | 6 | 433 | 179 |
| llama.cpp 1.2.0 with Apple Accelerate | 6 | 2,358 | 179 |
| **This engine** | 1 | **313** | **119** |
| llama.cpp 1.2.0, same settings | 1 | 101 | 55.5 |

(One run on 2026-12-23 with the machine fairly busy, load average 4-8; quieter runs give
higher numbers for both engines, e.g. 258 versus 195 decode at 6 threads on 2026-12-21.)

- Same model converted for llama.cpp; greedy output is byte-identical on all three test
  prompts, so both engines compute the same function. At 8 threads: 1,270 / 221 here versus
  404 / 135 for llama.cpp.
- llama.cpp hands batched matrix multiplies to Apple's Accelerate library (the chip's matrix
  coprocessor) once a batch reaches 32 tokens, which makes its prefill about 2x faster than
  this engine's. "Same settings" rows run llama.cpp in 16-token batches, so they use its own
  CPU kernels, which this engine's prefill beats by 2.7-3.1x. Decode is one token at a time
  and never uses Accelerate.
- **SmolLM2-1.7B-Instruct** (6.85 GB): decode 23.7-24.8 tokens/s at 6-8 threads versus
  21.0-21.8 for llama.cpp, 9.3 versus 6.7 at 1 thread. Decode then reads about 170 GB/s,
  close to the chip's 273 GB/s memory bandwidth, which narrows the gap. Prefill 101 tokens/s
  at 8 threads (llama.cpp: 35.5 plain, 207-336 with Accelerate).
- **Float16 weights** (half the bytes, float32 math): decode 245 to 337 tokens/s on 135M and
  25.7 to 40.5 on 1.7B (6 threads), with the same greedy output. See
  [`docs/float16.md`](docs/float16.md).
- **8-bit weights** (llama.cpp's Q8_0 format, integer dot products): 1.7B decode 84 tokens/s
  at 6 threads (llama.cpp Q8_0: 66), prefill 219 (llama.cpp: 389-442). 135M: decode 429 versus
  434. Perplexity +0.5% (1.7B) and +0.9% (135M) against float32, the same as PyTorch running
  the same 8-bit function. See [`docs/int8.md`](docs/int8.md).
- **4-bit weights** (llama.cpp's Q4_0): 1.7B decode 98 tokens/s at 6 threads, 107 at 8
  (llama.cpp Q4_0: 104 / 98), model 1 GB. Perplexity +8% on 1.7B, the same as PyTorch running
  the same 4-bit function; greedy text equal to llama.cpp's. Quantized prefill uses 4x4
  tiles (+5-20%). See [`docs/int4.md`](docs/int4.md).
- **Batching** (several requests per forward pass, continuous batching): total decode on
  1.7B Q8_0 rises from 87 to 179 tokens/s with 4 requests. See [`docs/batching.md`](docs/batching.md).
- **HTTP server** (`engine serve`): a hand-written HTTP/1.1 + JSON API with streaming,
  choices, chat messages and an API key, on the batching scheduler. See [`docs/server.md`](docs/server.md).
- **Prefix cache:** requests that share a prompt start reuse its keys and values (exact same
  output): 4 short-answer chat requests 1.2 s -> 0.69 s, 0.13 s when prompts repeat. See
  [`docs/prefix-cache.md`](docs/prefix-cache.md).
- **NVIDIA GPU** (`--device cuda`, hand-written CUDA kernels, no cuBLAS): on an RTX 3070 with
  float16 weights, decode 76 tokens/s on 1.7B (llama.cpp: 64-75) and 464 on 135M (394-422).
  Prefill 3,003 tokens/s on 1.7B, slower than llama.cpp's 6,097-9,609; it keeps twice the input
  precision. Same greedy output as PyTorch. See [`docs/cuda.md`](docs/cuda.md).
- CPU numbers vary by a few percent between runs; full tables, ranges and method in
  [`docs/benchmarks.md`](docs/benchmarks.md). Reproduce with `tools/bench_vs_llamacpp.sh`.

### How it got there

Each step was measured with `engine bench` and checked against PyTorch before moving on.

| Version | Time to first token | Decode |
|---|---|---|
| Recompute the whole sequence for every token | 2,570 ms | 0.23 tokens/s |
| + KV cache | 2,570 ms | 19.6 tokens/s |
| + thread pool (6 threads) | 511 ms | 66 tokens/s |
| + ARM NEON SIMD dot product | 81 ms | 139 tokens/s |
| + spin-wait pool with chunk claiming | 79 ms | 253 tokens/s |
| + register-blocked prefill (2x2 tiles, same sums) | 43-55 ms | 253 tokens/s (unchanged) |
| + float16 weights | **44-49 ms** | **337 tokens/s** |

The spin-wait step is where decode stopped being limited by arithmetic: at 253 tokens/s the
engine reads about 136 GB/s of weights, roughly half the chip's memory bandwidth; float16
halves the bytes per token. Register blocking changed prefill only, and every output is still
summed in the same order, so the generated text did not change by a single byte. Details in
[`docs/cpu-performance.md`](docs/cpu-performance.md).

## How it works

```
text ──► tokenizer ──► token ids ──► forward pass (30 layers) ──► logits ──► sampler ──► next token
          (BPE)                       │                                          │
                                      └── KV cache: keys and values of ◄─────────┘
                                          earlier tokens, reused each step
```

| Component | What it does | Design doc |
|---|---|---|
| Weight loader | Custom binary format, memory-mapped: the 538 MB model loads almost instantly, with no copying | [weight-format](docs/weight-format.md) |
| Forward pass | Embedding, 30 x (RMSNorm, grouped-query attention with RoPE, SwiGLU MLP), output layer | [forward-pass](docs/forward-pass.md) |
| Tokenizer | Byte-level BPE written by hand: special tokens, GPT-2 pre-tokenizer as a Unicode-aware scanner, rank-ordered merges | [tokenizer](docs/tokenizer.md) |
| Sampling | Greedy, temperature, top-k, top-p; seeded, reproducible on any machine | [sampling](docs/sampling.md) |
| KV cache | Stores each layer's keys and values; prefill once, then one token per step | [kv-cache](docs/kv-cache.md) |
| Threads and SIMD | Persistent thread pool (spin-then-sleep, lock-free chunk claiming); NEON fused multiply-add | [cpu-performance](docs/cpu-performance.md) |
| Library API | `Engine` + `GenerateRequest`: streaming callback, stop strings that may span tokens, per-request KV cache; the CLI is a thin layer over it | [library-api](docs/library-api.md) |
| Instruct model and chat | SmolLM2-1.7B-Instruct with its ChatML format; replies stop at `<|im_end|>` | [instruct-model](docs/instruct-model.md) |
| Float16 weights | Weight matrices stored as half precision, widened to float32 with NEON as they are read; converter verifies against PyTorch | [float16](docs/float16.md) |
| Constrained output | Answer with exactly one of a list of strings: a token trie masks the logits at each step; matches Hugging Face's `prefix_allowed_tokens_fn` | [constrained-output](docs/constrained-output.md) |

All heavy math goes through one small interface (`src/backend.h`), so faster or GPU versions can
replace it without touching the model code.

## Correctness

Every optimization is held to the same output, never "close enough":

- **Against PyTorch:** `engine verify` compares every logit and every layer's hidden state
  with Hugging Face Transformers. Largest logit difference on SmolLM2-135M: 5e-4 (tolerance
  1e-2); all 32 greedy tokens match on every test prompt.
- **Tokenizer:** exactly the same token ids as Hugging Face `tokenizers` running SmolLM2's
  original `tokenizer.json`, on 1,064 test texts (every pre-tokenizer rule, 400 random
  strings mixing scripts, emoji and special tokens, 600 number-heavy strings, real source
  files).
- **SmolLM2-1.7B-Instruct:** largest logit difference from PyTorch 0.0012, 32/32 greedy
  tokens; chat format identical to `apply_chat_template` on 12 conversations.
- **Sampling:** the same surviving tokens and probabilities (within 2.3e-7) as Hugging
  Face's samplers on 140 random cases.
- **Constrained output:** the same tokens and choice as Hugging Face's constrained greedy
  generation on 46 cases (tiny model and SmolLM2-135M); 1,000 sampled runs always give a
  valid choice.
- **8-bit and 4-bit weights:** tiny 8-bit and 4-bit models match PyTorch to 1e-6. Real 8-bit models cannot be
  compared logit by logit (rounding to 8 bits is a step function, so a 1e-7 difference can
  flip a value to the next step), so they are checked against float32 on a text: KL
  divergence, top-token agreement and perplexity agree with PyTorch's for the same function.
- **KV cache and threads:** cached output equals uncached; threaded output is bit-identical
  to single-threaded; ThreadSanitizer reports no data races.
- **Batching:** several sequences in one forward pass give bit-identical results to running
  each alone, for every weight format, and so do requests joining and leaving a running batch.
- **HTTP server:** end-to-end tests over real sockets give the same results as the library,
  for single, streaming and concurrent requests.
- **151 GoogleTest tests.** Each feature was also checked by breaking it on purpose and
  confirming a test fails ([`docs/testing.md`](docs/testing.md)).

## Quick start

Developed and tested on macOS (Apple silicon).

```sh
# Toolchain and Python (Python is only used to export weights and reference outputs)
xcode-select --install
brew install cmake
python3 -m venv .venv && source .venv/bin/activate
pip install -r tools/requirements.txt

# Export SmolLM2-135M (downloads about 270 MB) into models/smollm2-135m/
python tools/export_weights.py --model HuggingFaceTB/SmolLM2-135M --out models/smollm2-135m

# Optional: float16 copy (half the size, faster decode; no download)
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-f16
# Optional: 8-bit copy (Q8_0, a quarter of the size)
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q8 --q8
# Optional: 4-bit copy (Q4_0, embedding table kept at 8 bits)
python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-q4 --q4

# Build and test
cmake -S . -B build && cmake --build build          # add -DENGINE_CUDA=ON for NVIDIA GPUs
ctest --test-dir build             # add -LE slow to skip the real-model test

# Run
./build/engine generate models/smollm2-135m "The capital of France is" 20
./build/engine generate models/smollm2-135m "Once upon a time" 60 --temp 0.8 --top-p 0.9
./build/engine generate models/smollm2-135m "The capital of France is" 60 --stop '\n\n'
./build/engine generate models/smollm2-135m "Player action:" --choice " fold" --choice " call" --choice " raise 6"
./build/engine generate models/smollm2-1.7b-instruct "What is a KV cache?" 80 --chat   # after exporting it
./build/engine tokenize models/smollm2-135m/tokenizer.bin "Hello, world!"
./build/engine verify models/smollm2-135m/model.bin models/smollm2-135m/reference.bin
./build/engine bench models/smollm2-135m --prompt 64 --gen 64 --compare
./build/engine compare models/smollm2-135m models/smollm2-135m-q8 tests/fixtures/eval-text.txt
./build/engine serve models/smollm2-135m --port 8080      # HTTP API, see docs/server.md
```

Threads default to the number of performance cores; override with `--threads N`.

## Limitations

- Float32, float16, 8-bit (Q8_0) or 4-bit (Q4_0) weights, CPU only. Tested on SmolLM2-135M and SmolLM2-1.7B-Instruct; the
  engine reads all sizes from the file, so other Llama-architecture models with a byte-level
  BPE tokenizer should work, but have not been tested. The chat format is SmolLM2's.
- SIMD is ARM NEON; other CPUs use a scalar fallback.
- Batching shares one CPU: total throughput rises about 2x by 4 requests, then is limited by
  the matrix kernels' arithmetic speed.

## Next

- GPU: faster prefill, and 8-bit weights.
- Faster prefill for quantized weights (repacking weights at load, as llama.cpp does).

## Layout

| Path | What |
|---|---|
| `src/` | The engine: `engine` (public API), `scheduler` (continuous batching), `server` / `http` / `json` (HTTP API), `chat`, `constraint`, `weights`, `model`, `backend` (CPU or GPU), `ops`, `thread_pool`, `tokenizer`, `unicode`, `sampler`, `verify`, `main` |
| `src/cuda/` | The CUDA backend and its kernels (built with `-DENGINE_CUDA=ON`) |
| `tests/` | GoogleTest suites and fixtures (a tiny random model, the SmolLM2 tokenizer with test cases) |
| `tools/export_weights.py` | Hugging Face model to `model.bin`, `reference.bin`, `tokenizer.bin` |
| `tools/export_tokenizer.py` | `tokenizer.json` to `tokenizer.bin`, plus tokenizer test cases |
| `tools/convert_model.py` | Float32 model directory to float16, Q8_0 or Q4_0, with a new PyTorch reference |
| `tools/make_chat_cases.py` | Chat-format test cases from `apply_chat_template` |
| `tools/make_constraint_reference.py` | Hugging Face constrained-generation references for the tests |
| `tools/bench_vs_llamacpp.sh` | Benchmark against llama.cpp under matching settings |
| `tools/make_test_fixture.py`, `tools/gen_unicode_tables.py` | Regenerate the tiny test model and the Unicode tables |
| `docs/` | Design docs and benchmark results |
| `docs/review/` | Study notes and self-check questions, one per concept |

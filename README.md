# inference-engine

A small LLM inference engine written from scratch in C++. It loads a Llama-architecture
model's weights and generates text with no machine learning library.

Status: the forward pass matches the reference implementation, and a hand-written BPE
tokenizer matches Hugging Face's exactly, so the engine generates text from a text prompt,
greedily or with temperature / top-k / top-p sampling. A KV cache, a spin-wait thread pool and
ARM NEON SIMD bring SmolLM2-135M to about 250 tokens/s decode and 990 tokens/s prefill on an
M4 Pro CPU, from 0.23 tokens/s for the first version (`docs/benchmarks.md`).

Against llama.cpp on the same CPU, same model and float32 weights (identical greedy output):
decode is 1.3 to 1.4x faster than llama.cpp at 1, 6 and 8 threads, and prefill is about 2x
faster than llama.cpp's own CPU code but about 2 to 3x slower than llama.cpp using Apple's
Accelerate library. Reproduce with `tools/bench_vs_llamacpp.sh`.

## Setup (macOS)

```sh
# C++ toolchain
xcode-select --install        # if not already installed
brew install cmake

# Python is used only to export weights and reference outputs
python3 -m venv .venv
source .venv/bin/activate
pip install -r tools/requirements.txt
```

## Export a model

```sh
python tools/export_weights.py --model HuggingFaceTB/SmolLM2-135M --out models/smollm2-135m
```

This downloads the model (about 270 MB) and writes `model.bin`, `reference.bin`,
`tokenizer.bin` and the original tokenizer files into `models/smollm2-135m/`.

## Build and run

```sh
cmake -S . -B build
cmake --build build
./build/engine inspect models/smollm2-135m/model.bin
./build/engine verify models/smollm2-135m/model.bin models/smollm2-135m/reference.bin
./build/engine tokenize models/smollm2-135m/tokenizer.bin "Hello, world!"
./build/engine generate models/smollm2-135m "The capital of France is" 20
./build/engine generate models/smollm2-135m "Once upon a time" 40 --temp 0.8 --top-p 0.9
./build/engine bench models/smollm2-135m --prompt 64 --gen 64 --compare
```

`verify` runs the forward pass on the exported test prompts and compares every logit with
the reference. A tiny random model for fast tests lives in `tests/fixtures/tiny/`
(regenerate with `python tools/make_test_fixture.py` from inside `tools/`).

## Tests

```sh
ctest --test-dir build             # all tests (the real-model one needs models/smollm2-135m)
ctest --test-dir build -LE slow    # fast tests only
```

Unit tests for the math operations and the loader, plus end-to-end checks against PyTorch
on the tiny fixture and on SmolLM2-135M. GoogleTest is downloaded automatically. See
`docs/testing.md`.

## Layout

| Path | What |
|---|---|
| `src/` | The engine |
| `tools/export_weights.py` | Converts a Hugging Face model into the engine's file format |
| `tools/export_tokenizer.py` | Converts `tokenizer.json` into `tokenizer.bin`, and writes tokenizer test cases |
| `tools/bench_vs_llamacpp.sh` | Benchmarks this engine against llama.cpp under matching settings |
| `tools/gen_unicode_tables.py` | Generates the Unicode letter/number tables in `src/unicode_tables.inc` |
| `tests/` | GoogleTest unit and integration tests, and the tiny fixture |
| `docs/weight-format.md` | Design doc for the file format |
| `docs/forward-pass.md` | Design doc for the forward pass |
| `docs/testing.md` | Design doc for the tests |
| `docs/tokenizer.md` | Design doc for the tokenizer |
| `docs/sampling.md` | Design doc for sampling |
| `docs/kv-cache.md` | Design doc for the KV cache |
| `docs/cpu-performance.md` | Design doc for threads and SIMD |
| `docs/benchmarks.md` | Measured speed, by version |
| `docs/review/` | Study notes and self-check questions, one per concept |
| `models/` | Exported models (not in git) |

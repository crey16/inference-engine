# inference-engine

A small LLM inference engine written from scratch in C++. It loads a Llama-architecture
model's weights and generates text with no machine learning library.

Status: the forward pass matches the reference implementation. Generation is greedy and
recomputes everything each step; the KV cache is next.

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

This downloads the model (about 270 MB) and writes `model.bin`, `reference.bin` and the
tokenizer files into `models/smollm2-135m/`.

## Build and run

```sh
cmake -S . -B build
cmake --build build
./build/engine inspect models/smollm2-135m/model.bin
./build/engine verify models/smollm2-135m/model.bin models/smollm2-135m/reference.bin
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
| `tests/` | GoogleTest unit and integration tests, and the tiny fixture |
| `docs/weight-format.md` | Design doc for the file format |
| `docs/forward-pass.md` | Design doc for the forward pass |
| `docs/testing.md` | Design doc for the tests |
| `docs/review/` | Study notes and self-check questions, one per concept |
| `models/` | Exported models (not in git) |

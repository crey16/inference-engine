# Float16 weights (design doc 11)

## Goal
Store weight matrices in half precision (2 bytes instead of 4) while keeping all
arithmetic in float32. Two reasons:
1. **Decode speed on the CPU.** Generating a token reads every weight once, and decode is
   limited by memory bandwidth, so half the bytes should mean nearly twice the speed.
2. **The GPU backend (milestone 12)** will use float16 weights: a 1.7B model is 3.4 GB in
   float16, which fits the RTX 3070's 8 GB with room for the KV cache, and GPUs read float16
   natively. Doing it on the CPU first means the file format, converter and verification are
   finished and tested before any GPU work.

## Design
- **File format:** a new element type `F16 = 2` (`DType` in `src/weights.h`). Only 2-D weight
  matrices are float16; norm weights stay float32 (tiny and sensitive to rounding).
- **Weight references:** model weights are `WeightRef`s (pointer + element type) instead of
  raw `float*`. `linear()` picks the float32 or float16 loop; `weight_row()` reads an
  embedding row as float32. This is also the first piece of the backend seam: weights are no
  longer assumed to be CPU float arrays.
- **Arithmetic:** `dot_f16` loads 8 halves with NEON, widens them with `vcvt_f32_f16` and
  multiplies in float32, in exactly the same order as `dot`. On the same values the two give
  bit-identical results (`DotF16.MatchesFloat32OnConvertedValues`).
- **Software conversion:** `half_to_float` / `float_to_half` (round to nearest, ties to
  even) for non-ARM CPUs and for tests. Checked against the ARM hardware conversion on all
  65,536 halves and 400,000 floats.
- **Converter:** `tools/convert_model.py --in DIR --out DIR-f16` reads a float32 `model.bin`,
  rounds each matrix to float16, writes the new file, and computes a new `reference.bin`
  with PyTorch using the rounded weights and float32 math, which is exactly what the engine
  computes. No download needed.

## Why so little is lost
SmolLM2 was trained and published in **bfloat16** (8 exponent bits, 7 mantissa bits).
Float16 has 5 exponent bits and 10 mantissa bits, so it holds every bfloat16 value exactly
unless it is very small (below 6.1e-5, float16's normal range) or very large. Rounding the
135M model to float16 changed **0.0027%** of its weights. On all three reference prompts
the float16 models give the same greedy tokens as the original float32 ones, and logits within
0.0014 of the float32 reference.

## Results (2026-12-23, M4 Pro, 6 threads, 64-token prompt + 64 generated)
| Model | Float32 decode | Float16 decode | Speedup | Prefill (both) |
|---|---|---|---|---|
| SmolLM2-135M | 245 tokens/s | 337 tokens/s | 1.37x | ~800-870 tokens/s |
| SmolLM2-1.7B-Instruct | 25.7 tokens/s | 40.5 tokens/s | 1.58x | ~53-55 tokens/s |

Prefill hardly changes: it does many tokens per weight read, so arithmetic, not memory,
limits it. At 40.5 tokens/s the 1.7B model reads 3.42 GB x 40.5 = about 139 GB/s, half the
chip's 273 GB/s, so the conversion instructions now cost something. Reading float16 with
fewer conversions (or float16 multiply-adds) is a possible next step.

**llama.cpp with float16 weights** is slower than with float32 on this CPU (1.7B decode 15.9
versus 22.3 tokens/s at 6 threads), because its float16 CPU path also rounds the activations
to float16 and is not one of its fast paths. Our float16 decode is 2.2x its float16 decode at
6 threads (35.0 versus 15.9 in that run, machine load 6-8) and 2.8x at 1 thread. People
running llama.cpp on a CPU use its quantized formats (Q8_0, Q4) instead, so this comparison
is recorded for completeness, not as a headline. Greedy text is identical in all three:
our float16, our float32 and llama.cpp float16.

## Verification
- `engine verify` on the float16 models: 135M within 4.8e-4 of PyTorch (same rounded
  weights), 1.7B-Instruct within 0.0015; 32/32 greedy tokens on every prompt.
- Tests: `Half.*` (hardware comparison, round trip, known values), `DotF16`, `LinearF16`
  (also with threads), `TinyModelF16.MatchesPyTorchReference` (fixture
  `tests/fixtures/tiny-f16`), and the slow `Float16Models.MatchPyTorchReference`.
- Mutation checks (2026-12-23), all caught: subnormal exponent off by one, truncation instead
  of rounding, wrong tail offset, high half converted as the low half, embedding row read
  as float32.

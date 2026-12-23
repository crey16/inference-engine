# 8-bit weights (Q8_0)

## Goal
Decode reads every weight once per token, so its speed is set by how many bytes it reads
(`docs/cpu-performance.md`). Float16 halved the bytes; 8-bit weights roughly halve them again.
The format is llama.cpp's Q8_0, so the comparison with llama.cpp is like for like.

## Format
Each row of a weight matrix is cut into blocks of 32 values. A block is stored as:

| Field | Type | Meaning |
|---|---|---|
| `d` | float16 | scale = max \|w\| / 127 over the block |
| `qs[32]` | int8 | round(w / d), so -127..127 |

34 bytes per 32 weights = 8.5 bits per weight (float32: 32, float16: 16). Weight i is
`d * qs[i]`. One scale per block means a block of small weights keeps its precision even when
a neighbouring block holds a large value. Rounding is C's `roundf` (halves away from zero),
the same rule as llama.cpp's reference quantizer, so the Python and C++ quantizers agree bit
for bit. Rows must be a multiple of 32 long; the loader rejects anything else.

In the file, a Q8_0 tensor has dtype 3, its shape in values (not bytes), and
`rows * cols / 32 * 34` bytes of blocks. Norm weights stay float32.

## Computing with it
The layer input is quantized too, once per `linear` call and with the same rule: each block
of 32 inputs gets its own scale. Then each block's dot product is 32 multiplies of 8-bit
integers summed exactly in 32-bit integers (`vdotq_s32` does 16 of them in one instruction),
and the float work is one multiply-add per block: `sum += (d_x * d_w) * integer_sum`. This is
what llama.cpp does for Q8_0.

- Decode: one dot product per output, one weight row at a time (fastest, as with float).
- Prefill: 2 x 2 tiles, each output summed in exactly the single dot product's order, so
  prefill and decode give identical numbers.
- The embedding lookup dequantizes one row (`d * q`); the tied output layer uses the int8 path.

## Verification: why exact comparison stops working
Converting to Q8_0 is done by `tools/convert_model.py --q8`. Its PyTorch reference computes the
same function: dequantized weights, and a hook on every linear layer that quantizes the input
the same way (`fake_quantize_q8_0`).

- **Tiny model** (`tests/fixtures/tiny-q8`, hidden 64 so rows are whole blocks): the engine
  matches this reference to about 1e-6, like the float models. This checks the arithmetic.
- **Real models** do *not* match at 0.01: logits differ by up to ~1. The reason is not a bug.
  Rounding an input to 8 bits is a step function. When a value lies almost exactly between two
  steps, a float32 difference of one part in ten million (from a different summation order)
  puts it on the other step. Measured in PyTorch alone on 135M: nudging the layer-0 input by
  1e-7 (relative) moves layer 1's output by 0.04 with 8-bit inputs, versus 0.000008 without.
  Real models have large activations, so one step is large, and the change propagates.

So real 8-bit models are checked the way quantization is normally evaluated: against the
float32 model, on a text (`tests/fixtures/eval-text.txt`, written for this project), with
`engine compare` / `compare_models`:

- **KL divergence** at each position between the two next-token distributions (how much
  probability moved), averaged.
- **Top-token agreement**: how often both pick the same most likely token.
- **Perplexity** of each model on the text.

| Model (653 positions) | Perplexity f32 -> Q8_0 | Mean KL | Top token same |
|---|---|---|---|
| 135M, this engine | 14.577 -> 14.708 (+0.90%) | 0.00500 | 96.8% |
| 135M, PyTorch same function | 14.577 -> 14.745 (+1.15%) | 0.00504 | 97.1% |
| 1.7B-Instruct, this engine | 7.576 -> 7.612 (+0.48%) | 0.00212 | 97.2% |
| 1.7B-Instruct, PyTorch same function | 7.576 -> 7.599 (+0.31%) | 0.00211 | 97.2% |
| float16 (both models), this engine | unchanged | 0.000000 | 100% |

The engine's float32 perplexity equals PyTorch's to 4 decimals, and the 8-bit statistics agree
with PyTorch's (the small perplexity gap is the rounding-flip noise above). The larger model
loses less. The slow test `Q8Models.QualityCloseToFloat32` requires KL < 0.01, top-token
agreement > 95% and perplexity within +2%.

## Results
Against llama.cpp 1.2.0 with the same models quantized by its own `llama-quantize ... Q8_0`
(one run each, machine load 5-9; `tools/bench_vs_llamacpp.sh <threads> <q8_0 gguf> <q8 dir>`):

| Model | Threads | This engine prefill / decode | llama.cpp prefill plain / Accelerate | llama.cpp decode |
|---|---|---|---|---|
| 135M | 1 | 590 / 291 | 834 / 849 | 230 |
| 135M | 6 | 1530 / 420 | 2611 / 3785 | 445 |
| 135M | 8 | 1631 / 319 | 2749 / 3714 | 393 |
| 1.7B-Instruct | 1 | 46.1 / 27.4 | 83.4 / 84.4 | 29.6 |
| 1.7B-Instruct | 6 | 180 / 76.2 | 401 / 416 | 64.0 |
| 1.7B-Instruct | 8 | 194 / 77.1 | 433 / 413 | 40.9 (noisy) |

- **Decode is about even** with llama.cpp: ahead on 1.7B at 6 threads (76 vs 64), slightly
  behind at 1 thread and on 135M. Against our own float16, 1.7B decode went 44.6 -> 76.
- **Prefill is about 2x behind** llama.cpp's Q8_0 kernels, which use the chip's 8-bit matrix
  instruction (`smmla`, part of ARM's i8mm extension: a 2x8 by 8x2 integer multiply in one
  instruction). That is the obvious next step for prefill.
- **Same text:** greedy output is byte-identical to llama.cpp Q8_0 on 5 of 6 prompt/model
  pairs; the sixth agrees for about 18 tokens and then picks the other of two nearly tied
  tokens inside a repetition loop (rounding differences: llama.cpp rounds inputs halves-to-even
  on ARM, and sums in a different order).

## Tests
`tests/q8_test.cpp`: quantizer rules (scale, halves away from zero, zero block, independent
blocks, error at most half a step), the int8 dot product against an exact sum, `linear` equal
to the dot product exactly for any rows and threads, dequantized embedding rows, file size
rules, the tiny model against PyTorch, and `compare_models` on known cases. Slow:
`Q8Models.QualityCloseToFloat32`.

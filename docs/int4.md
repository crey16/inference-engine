# 4-bit weights (Q4_0)

## Why
Decode reads every weight once per token, so its speed is set by memory traffic. Q8_0 cut
the 1.7B model from 3.4 GB (float16) to 1.8 GB; 4 bits cut it to about 1 GB.

## Format
llama.cpp's Q4_0, dtype 4 in the weight file (`docs/weight-format.md`). Each block of 32
weights is 18 bytes: a float16 scale `d` and 16 bytes of 4-bit values, two per byte. Byte j
holds value j in its low 4 bits and value j + 16 in its high 4 bits. A stored v (0..15) means
`d * (v - 8)`, so the values are -8..7.

Quantizing (llama.cpp's rule, `quantize_row_q4_0` / `Q4Tensor`): `d = (the value with the
largest |w|) / -8`, so that value becomes exactly -8 and keeps its sign; then
`v = min(15, trunc(w / d + 8.5))`. The rule is asymmetric: -8 is reachable, +8 is not, so
the top is clamped to 7.

**The embedding table stays Q8_0.** In SmolLM2 it is also the output layer (tied weights),
which is especially sensitive; llama.cpp also keeps it at a higher precision (Q8_0 for 135M,
Q6_K for 1.7B). Norm weights stay float32.

## Kernel
Same as Q8_0 (`docs/int8.md`): inputs are quantized to Q8_0, each block's dot product is
exact in 32-bit integers (`vdotq_s32`), then scaled by `d_x * d_w`, summed in the same fixed
order. The only new step is unpacking: mask the low 4 bits, shift down the high 4 bits,
subtract 8 (`load_w`, REVIEW(nibble-unpack)), giving the two 16-value int8 vectors that the
Q8_0 kernel loads directly. The tile code is a template on the weight block type, so both
formats share it; bit-exactness between prefill and decode carries over.

## Correctness
- **Tiny model** (`tests/fixtures/tiny-q4/`): matches PyTorch running the same 4-bit function
  (weights take their Q4_0 values, inputs to every linear layer are fake-quantized to Q8_0)
  to 1.2e-6.
- **Kernel tests:** the quantizer's nibble layout, scale and clamp; `dot_q4_0` against an
  exact block sum; `linear` equal to `dot_q4_0` exactly (rows, block counts, threads);
  batching bit-identical to solo runs.
- **Real models**, against float32 on `tests/fixtures/eval-text.txt` (`engine compare`), with
  PyTorch on the same 4-bit function for reference:

| Model | Perplexity | Mean KL (nats) | Same top token |
|---|---|---|---|
| 135M, engine | 14.58 -> 18.07 (+24.0%) | 0.221 | 73.4% |
| 135M, PyTorch | 14.58 -> 18.02 (+23.7%) | 0.221 | 73.8% |
| 1.7B, engine | 7.58 -> 8.18 (+8.0%) | 0.093 | 84.5% |
| 1.7B, PyTorch | 7.58 -> 8.18 (+8.0%) | 0.093 | 84.2% |

  The engine agrees with PyTorch, so the losses come from the format, not the code. 4 bits is
  a real quality cost (Q8_0 was +0.5% / +0.9%); small models suffer most. Q4_0 is the
  simplest 4-bit format: newer ones (llama.cpp's K-quants) add per-sub-block minimums and
  better scale search to lose less.
- **Greedy text** for 3 prompts on 135M is byte-identical to llama.cpp with its own Q4_0 file.

## Speed (M4 Pro, `tools/bench_vs_llamacpp.sh`, one run each)
GGUFs made locally with `llama-quantize <model>-f32.gguf <model>-q4_0.gguf Q4_0`.

| Model, threads | Prefill: engine / llama.cpp | Decode: engine / llama.cpp |
|---|---|---|
| 1.7B, 1 | 44 / 84 | 28.1 / 28.0 |
| 1.7B, 6 | 177 / 417-422 | 98 / 104 |
| 1.7B, 8 | 208 / 356-368 | 107 / 98 |
| 135M, 6 | 831 / 2555-3644 | 392 / 467 |

Decode 1.7B: float16 40.5, Q8_0 84, Q4_0 98-107 tokens/s. Q4_0 decode gains less than the
byte count suggests (0.56x of Q8_0's bytes, 1.2x the speed): at 4 bits the unpacking and
the integer math start to matter, not only memory. Prefill is slower than Q8_0 (177 against
219) because it is compute-bound and pays for the unpacking; llama.cpp's prefill lead comes
from repacking weights at load (see `docs/int8.md`).

## When to use which
For SmolLM2-1.7B-Instruct as an application's model, Q8_0 is the default: nearly float32
quality at 84 tokens/s. Q4_0 suits memory-limited machines or when decode speed matters more
than +8% perplexity.

## Update: 4x4 tiles for quantized prefill
The quantized kernels now use 4x4 tiles for prefill (2x2 before; decode still goes one weight
row at a time). Each output keeps its own accumulators, so the tile shape changes no result
(sampled output byte-identical before and after; tests cover full and partial tiles). Measured
side by side with the 2x2 build on 1.7B, 128-token prompt, 6 threads, three alternating runs:
Q4_0 prefill +11-20% (about 180-208 -> 207-231 tokens/s), Q8_0 mixed to about +5%, 135M Q8_0
1221 -> 1746 tokens/s at 8 threads. 2x4 and 4x2 were in between. Loading each block once per
tile explicitly (instead of once per row and column pair) changed nothing: the compiler had
already done it. The machine was warm and runs were noisy (+-10%), so treat these as ranges.


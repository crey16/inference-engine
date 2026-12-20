# Forward pass (design doc 02)

## Goal
Turn a list of token ids into logits (one score per vocabulary entry for the next token)
using the weights in `model.bin`, with results that match Hugging Face's `LlamaForCausalLM`
to within float rounding. Correctness first: this version is the simplest one that is
right, and it is the baseline every later optimization is measured against.

## Where it lives
- `src/tensor.h`: `Matrix`, a row-major 2-D array of floats.
- `src/ops.*`: the math (`linear`, `rmsnorm`, `softmax`, `silu`, `apply_rope`, `dot`).
- `src/model.*`: `Model`, which wires the ops into the Llama architecture.
- `src/verify.*` and `tests/`: the comparison with PyTorch (see `docs/testing.md`).

## The computation
For a prompt of T tokens, with SmolLM2-135M's sizes in brackets:

| Step | Operation | Output shape |
|---|---|---|
| 1 | Embedding: copy row `ids[t]` of the embedding table | T x 576 |
| 2 | Repeat for each of the 30 layers: | |
| 2a | `h += attention(rmsnorm(h))` | T x 576 |
| 2b | `h += mlp(rmsnorm(h))` | T x 576 |
| 3 | Final `rmsnorm` | T x 576 |
| 4 | `linear` with the output matrix (the embedding table, shared) | T x 49152 |

Rows are token positions and columns are features throughout.

**Attention** (one layer):

| Step | Operation | Shape |
|---|---|---|
| q, k, v | three `linear`s | q: T x 576 (9 heads x 64), k and v: T x 192 (3 heads x 64) |
| RoPE | rotate every head of q and k by its position | unchanged |
| scores | for head h and position t: `dot(q[t], k[s]) / sqrt(64)` for s = 0..t | t + 1 per (h, t) |
| weights | `softmax` of the scores | t + 1 |
| mix | weighted sum of `v[s]` | T x 576 |
| out | `linear` with o_proj | T x 576 |

**MLP** (one layer): `down(silu(gate(x)) * up(x))`, widening 576 to 1536 and back.

## Decisions

1. **One minimal tensor type.** `Matrix` is shape plus a `std::vector<float>`: no strides,
   views, broadcasting or autograd. Every tensor in the forward pass is 2-D (positions by
   features), and heads are handled by pointer offsets into a row (`row(t) + h * head_dim`)
   rather than by reshaping. Less general, but every memory access is visible in the code.
2. **All heavy math goes through `ops.h`.** `model.cpp` contains the architecture and no
   inner loops of its own except attention's score and mix loops. A faster `linear`
   (threads, SIMD, CUDA) replaces one function without touching the model.
3. **float32 everywhere.** Matches the exported weights and the reference, so differences
   are only rounding. Lower precision (bf16, int8) is a later, measured decision.
4. **Ops return new matrices.** `linear` and `rmsnorm` allocate their output. Simple and
   safe; allocation cost is small next to the matrix multiplies for now, and reusing
   buffers is an easy later optimization once a profiler says it matters.
5. **Weights are pointers into the memory-mapped file.** `Model` keeps `const float*`
   into the `WeightFile`, so nothing is copied at load time. The constructor checks every
   weight's shape against the config, so a wrong file fails at load with the tensor's
   name, not as garbage output.
6. **RoPE uses the "split halves" layout.** Element i is paired with element
   i + head_dim/2, matching Hugging Face's `rotate_half`. (The original RoPE paper pairs
   neighbours, 2i with 2i+1; using that layout with these weights would be silently wrong.)
7. **Grouped-query attention by index.** Query head h reads key/value head
   `h / (n_heads / n_kv_heads)`. The k and v matrices are never copied out to 9 heads.
8. **Causal masking by loop bounds.** Position t only loops over s = 0..t. There is no mask
   matrix and no -infinity entries.
9. **Generation recomputes everything.** `generate_greedy` calls `forward` on the whole
   sequence for every new token and keeps only the last row's logits. Deliberately naive:
   it is the "before" in the KV-cache before/after comparison.

## Cost
Per token, the forward pass does one multiply-add per weight in the linear layers:
about 106M for the 30 layers plus 28M for the output layer, so roughly 270 million
floating-point operations (counting a multiply-add as two). Attention's score and mix loops
add about 4 x T x 576 x 30 operations per token, which is small until T reaches the
thousands.

Generating n tokens after a T-token prompt without a cache runs the forward pass on
T + 1, T + 2, ..., T + n tokens, so the work grows with the square of the length. With a KV
cache, each new token needs one token's worth of work.

Each new token also reads every weight once (538 MB in float32). On a laptop that memory
traffic, not arithmetic, is expected to be the limit; the benchmarks will check that.

## Verified by
`engine verify` and the `TinyModel` / `SmolLM2_135M` tests. On SmolLM2-135M (2026-12-19): the
largest logit difference from PyTorch is about 1.3e-4, every position's top token agrees,
and the first 8 greedy tokens match on all three prompts.

## What changes next
- **KV cache.** `forward` gains a starting position, and attention reads earlier keys and
  values from a cache instead of recomputing them. The `EarlierPositionsIgnoreLaterTokens`
  test is the property that makes this valid.
- **Speed.** `linear` gets threads, then SIMD. Buffer reuse if profiling shows allocation.

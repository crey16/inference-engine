# Weight file format (design doc 01)

## Goal
Get a Hugging Face model's weights, and known-correct outputs to test against, into
files the C++ engine can read with no third-party library.

## Decision
One simple container format, used for two files:

- `model.bin`: the model config plus every weight tensor as float32.
- `reference.bin`: inputs and outputs from the reference implementation
  (token ids, logits, per-layer hidden states, greedy continuations).

Both are written by `tools/export_weights.py` and read by `src/weights.cpp`.

## Layout
All integers are little-endian.

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes | `IENG` |
| version | u32 | 1 |
| config_len | u32 | 48 for a model file, 0 for a reference file |
| config | config_len bytes | see below |
| n_tensors | u32 | |
| tensor table | n_tensors entries | see below |
| tensor data | bytes | each tensor starts on a 64-byte boundary |

Tensor table entry:

| Field | Type |
|---|---|
| name_len | u32 |
| name | name_len bytes, UTF-8 |
| dtype | u32 (0 = float32, 1 = int32, 2 = float16, 3 = Q8_0: blocks of a float16 scale + 32 int8, see `docs/int8.md`; 4 = Q4_0: blocks of a float16 scale + 16 bytes of packed 4-bit values, see `docs/int4.md`) |
| ndim | u32 |
| dims | ndim x u64 |
| offset | u64, from the start of the file |
| nbytes | u64 |

Config block (twelve 4-byte fields, 48 bytes): vocab_size, hidden_size, n_layers,
n_heads, n_kv_heads, intermediate_size, max_position_embeddings, rms_norm_eps (f32),
rope_theta (f32), bos_token_id, eos_token_id, tie_word_embeddings.

## Why this and not something else
- **Not safetensors directly:** its header is JSON, which would add a JSON parser to the
  C++ side, and the stored precision varies by model. Converting once in Python keeps the
  engine dependency-free and always float32.
- **Table before data, with absolute offsets:** the reader parses a small header and then
  points into the file. No tensor data is copied.
- **64-byte alignment:** lets tensors be used in place by SIMD code later, and matches a
  cache line.

## Conventions worth knowing
- Tensor names are Hugging Face's, for example `model.layers.0.self_attn.q_proj.weight`.
- Linear layer weights have shape `[out_features, in_features]`, row-major. So
  `y = W x` reads row `i` of `W` to produce `y[i]`.
- If the output layer shares weights with the token embedding (`tie_word_embeddings = 1`),
  `lm_head.weight` is not stored; use `model.embed_tokens.weight`.
- In `reference.bin`, `prompt0/hidden/0` is the embedding output and `prompt0/hidden/k` is
  the output of layer `k-1`. The last one is taken before the final normalization.

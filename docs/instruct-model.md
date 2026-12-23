# SmolLM2-1.7B-Instruct and the chat format (design doc 10)

## Goal
Run an instruction-tuned model that follows requests, verified against PyTorch like the
135M base model, and give it prompts in the exact format it was trained on.

## The model
SmolLM2-1.7B-Instruct: same Llama architecture, larger. Hidden size 2048, 24 layers,
32 query heads and 32 key/value heads (no grouping), intermediate size 8192, 8,192-token
context, RoPE theta 130,000, tied embeddings. 1.71 billion parameters, 6.85 GB in float32.
No engine code had to change: every size is read from `model.bin`.

```sh
python tools/export_weights.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --out models/smollm2-1.7b-instruct
./build/engine verify models/smollm2-1.7b-instruct/model.bin models/smollm2-1.7b-instruct/reference.bin
./build/engine generate models/smollm2-1.7b-instruct "What is the capital of France?" 60 --chat
```

**Verified (2026-12-23):** largest logit difference from PyTorch 0.0012 (tolerance 0.01),
32/32 greedy tokens on all three prompts; greedy text identical to llama.cpp on the same
prompts. Errors grow with depth and size (last-layer hidden state 0.013 versus 9e-4 on
135M) but stay far below the tolerance.

## The chat format (`src/chat.h`)
An instruct model is trained on conversations in one exact layout (ChatML for SmolLM2):

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

`format_chat(messages)` writes this. If the conversation has no system message, SmolLM2's
default one is added, as its template does. The reply ends with `<|im_end|>`, which is the
model's end-of-text token (id 2), so generation stops at the end of the reply.
`GenerateRequest::messages` uses it; the CLI has `--chat` and `--system`. Chat works with
`choices` (constrained output) and stop strings.

The template is written out by hand rather than with a Jinja template engine. It is
specific to SmolLM2; another model family needs its own function.

**Verified:** text and token ids equal `apply_chat_template` plus the original tokenizer on
12 conversations (single and multi-turn, system or not, empty messages, Unicode, numbers,
special-token text inside a message).

## Found along the way: the tokenizer's digit step
SmolLM2's real tokenizer isolates digits before the GPT-2 split; `transformers` 5 drops
that step when it saves the tokenizer, and the original export had used the saved copy.
Fixed and documented in `docs/tokenizer.md`, "The digit step".

## Security note for applications
Text inside a message that looks like a special token (`<|im_start|>`) is turned into that
token, by Hugging Face and by this engine. Someone who controls message text could fake a
new turn. Applications that put user-written text into prompts should strip or escape
those markers first.

## Performance (2026-12-23, M4 Pro, float32, 64-token prompt + 64 generated)
| Threads | Prefill (ours) | Decode (ours) | llama.cpp decode | llama.cpp prefill, plain / Accelerate |
|---|---|---|---|---|
| 1 | 11.1 tokens/s | 9.95 tokens/s | 6.8 | 7.7 / 270 |
| 6 | 49.0 | 24.7 | 22.3 | 38.3 / 307 |
| 8 | 58.1 | 25.3 | 22.2 | 40.3 / 188 |

Decode is 1.1-1.5x llama.cpp's float32 CPU decode, a smaller lead than on 135M (1.3-1.7x):
at 25 tokens/s the engine reads 6.85 GB x 25 = about 170 GB/s, roughly 63% of the M4 Pro's
273 GB/s, so both engines are close to the memory-bandwidth limit. Prefill is 6x slower
than llama.cpp with Apple Accelerate. Machine load was high (8-17) during these runs.

For the poker use, a reply of a few tokens costs mostly prefill: a 70-token prompt takes
about 1.1 s at 8 threads. Faster prefill (blocked matrix multiply), quantization (decode),
and the GPU are the ways to bring that down.

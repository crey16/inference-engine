# Batching (M13)

## Goal
Run several requests at once (for example several AI players thinking at the same time) so
that the total throughput rises, without changing any request's result.

## Why it helps
Decode makes one token per step, and each step reads every weight once. With B sequences in
the same forward pass, each weight read is used for B rows instead of one, so B tokens cost
little more than one, until the arithmetic, not the memory, becomes the limit.

## Pieces
- **`Model::forward_batch(items)`**: each item is the new tokens of one sequence plus its own
  `KVCache`. All items' tokens become rows of the same matrices for every matrix multiply,
  RMSNorm and the MLP. Attention is the only step where rows interact; it is done per item,
  with that item's cache and positions (split across threads by (item, head) pairs). Items may
  mix whole prompts and single decode tokens. Returns one logits row per item.
  `forward(ids, cache)` is now a batch of one, so there is a single code path.
- **`Sequence`** (`src/engine.h`): all the state of one request (tokens, cache, sampler,
  constraint, text, streaming position) and the per-token rules (stop strings, end-of-text,
  choices, streaming hold-back) in `accept()`. These rules used to live in a loop in
  `generate()`; now they exist once and every driver uses them.
- **`Engine::generate_batch(requests)`**: runs all requests together; each step is one
  `forward_batch` over those still running. `generate()` is a batch of one.
- **`Scheduler`** (`src/scheduler.*`): continuous batching for requests that arrive over time,
  from any thread. One worker thread re-forms the batch at every step: finished requests leave
  at once, waiting ones join (their prompt goes through in the same pass as the others' next
  tokens), up to `max_batch`. `submit()` checks the request immediately and returns a
  `std::future`.

## Correctness: batching never changes results
Each row's numbers do not depend on the other rows: the matrix kernels sum every output in a
fixed order whatever the row count (`docs/cpu-performance.md`, `docs/int8.md`), 8-bit inputs
are quantized per row, and attention is per item. So the tests demand exact equality:

- `ForwardBatch.EqualsEachSequenceAlone`: a fresh prompt, a decode step on a filled cache and a
  single token in one pass equal three solo runs bit for bit, for float32, float16 and Q8_0, at
  1 and 4 threads; the caches then continue identically.
- `GenerateBatch.EqualsEachRequestAlone`: greedy, sampled, stop-string, choice and one-token
  requests (finishing at different steps for different reasons) give exactly the solo results.
- `GenerateBatch.StreamsAndCancelsPerRequest`: streamed pieces add up per request; a request
  that cancels stops alone.
- `SchedulerTest.*`: 21 requests from 3 threads with `max_batch` 3; a request that arrives half
  way through another; bad requests rejected at `submit`; shutting down with work left fails
  the futures instead of hanging. ThreadSanitizer clean.

## Results
`engine bench <dir> --prompt 64 --gen 32 --batch B --threads 6` (2026-12-23, one run each):

| 1.7B-Instruct | batch 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Q8_0, total decode tokens/s | 87 | 135 | 179 | 175 | 183 |
| float16, total decode tokens/s | 46 | 76 | 87 | 87 | 85 |

Throughput doubles by batch 4 and then stays flat, at about the prefill speed (~220 tokens/s
for Q8_0, ~110 for float16). From there each step is like a small prefill: compute-bound, so
the matrix kernel's arithmetic speed is the ceiling. Faster prefill kernels would raise it.
Per-sequence speed falls as the batch grows (67 tokens/s each at batch 2), so `max_batch`
trades latency for throughput.

## Limits
- One worker thread and one thread pool: requests share the CPU; they do not get more of it.
- KV caches are allocated per request for prompt + max_tokens (1.7B: about 0.4 MB per token,
  so a 1,000-token request takes ~400 MB).
- A long prompt joining the batch delays the others' next token by its prefill time. Splitting
  prompts into chunks ("chunked prefill") would bound that.

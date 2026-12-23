# Prefix cache

## Problem
Short-answer requests (pick one of a few choices) are almost all prompt: ~100 prompt tokens,
1-2 generated. Prompt processing is compute-bound, so batching does not help (`docs/batching.md`):
4 such requests at once on 1.7B Q8_0 took 4 x 0.3 s. But requests from one application share
most of their beginning: the same system message, the same instructions, the same chat-template
tokens.

## Idea
After a request's prompt has been processed, keep a copy of its keys and values. A new request
looks for the stored prompt that shares the longest beginning with it, copies those positions
into its own KV cache, and processes only the rest.

**It changes no result.** A position's keys and values depend only on the tokens up to it, and
the engine gives bit-identical results when a prompt is fed in pieces (each output is summed in
a fixed order whatever the number of rows; `CacheInPiecesMatchesWholeSequence` checks this
exactly). At least one prompt token is always recomputed, because its logits are needed to pick
the first generated token.

## Implementation
- `PrefixCache` (`src/engine.*`): a list of entries (prompt tokens + a trimmed `KVCache`), a
  byte limit, least-recently-used eviction, a mutex (requests are set up on the submitting
  threads; prompts are stored from the scheduler thread). A new prompt that starts with a
  stored one replaces it; a prompt already covered by a longer stored one is not stored again.
  Lookup compares token by token with each entry: fine for tens of entries (a token trie
  would scale further).
- `Sequence` restores at construction and stores after its prompt has been processed.
  `GenerateResult::cached_prompt_tokens` (JSON `cached_tokens`) reports the reuse.
- Off by default in the library (`Engine::enable_prefix_cache(bytes)`); on in `engine serve`
  (`--prefix-cache-mb`, default 512; 1.7B needs ~0.4 MB per cached token, 135M ~0.09 MB).

## Results (1.7B Q8_0, 6 threads, `engine serve`, ~100-token chat prompt with 3 choices)
| | 1 client | 4 clients at once |
|---|---|---|
| No prefix cache (earlier measurement, ~70-token prompt) | 0.31 s | 1.20 s |
| First round, cache filling (clients 2-4 reuse the 59 shared tokens) | 0.49 s | 0.69 s |
| Same prompts again (100 of 101 tokens reused) | 0.07 s | 0.13 s |

The realistic case is the middle row: every request's game state differs, but the shared
system message and template are reused.

## Tests
`PrefixCacheTest.ResultsIdenticalToNoCache` (stored, longer, identical, forked and unrelated
prompts; greedy and sampled; single, batched and scheduled; exact equality and the expected
reuse counts) and `PrefixCacheTest.StaysWithinItsMemoryLimit`. Mutation-checked (reusing one
position too many, or the whole prompt, both fail). ThreadSanitizer clean.

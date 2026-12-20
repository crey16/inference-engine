# KV cache (design doc 06)

## Goal
Make generation cost one token's worth of work per new token instead of rerunning the
whole sequence, without changing any output.

## Why it is valid
With a causal mask, the key and value of the token at position s depend only on tokens
0..s. Appending tokens later never changes them (the `EarlierPositionsIgnoreLaterTokens`
test checks exactly this). So each layer's keys and values can be computed once, stored,
and reused for every later token.

## Design
- **`KVCache`** holds, per layer, a key matrix and a value matrix of
  `[capacity, n_kv_heads x head_dim]`, rows indexed by position, plus `size()`, the number
  of positions filled. Memory is allocated up front for `capacity` tokens, so nothing is
  reallocated mid-generation.
- **One forward pass for everything.** `forward(new_ids, cache)` runs only the new tokens,
  at positions `cache.size() ...`. It writes their keys and values into the cache and
  attends over all cached positions. The old `forward(ids)` is now this function with a
  fresh cache, so the existing reference tests exercise the cache code too.
- **Absolute positions for RoPE.** A token is rotated by its position in the sequence, not
  its index in the current batch, so splitting the input differently cannot change results.
- **`size()` is updated only after every layer has written**, so a call that throws (for
  example "cache is full") leaves the cache as it was.
- **Generation:** prefill sends the whole prompt in one call; each decode step sends one
  token. `generate(..., use_cache = false)` keeps the old loop as the benchmark baseline.

## Memory
Per token: 2 (key, value) x 30 layers x 192 floats x 4 bytes = **46 KB** for SmolLM2-135M.
A full 8,192-token context would need 377 MB. Grouped-query attention (3 key/value heads
for 9 query heads) makes this 3x smaller than it would otherwise be. The cache is sized
to prompt + requested tokens, so typical runs use a few MB.

## Cost
Without the cache, generating n tokens after a T-token prompt runs the model on
T+1, T+2, ..., T+n tokens: work grows with the square of the length. With the cache,
each decode step is one token through every layer, plus attention over the cached
positions (small until contexts reach thousands of tokens).

## Results
See `docs/benchmarks.md`. On an M4 Pro, 64-token prompt, 64 new tokens:
decode **0.23 tokens/s without the cache, 19.6 tokens/s with it (85x)**. The gap grows with
sequence length.

## Verified by
- `TinyModel.CacheInPiecesMatchesWholeSequence`: the prompt fed in chunks of 1, 3, 7 and
  17 tokens gives the same logits as feeding it whole.
- `TinyModel.CachedGenerationMatchesUncached`: identical tokens, greedy and sampled.
- `TinyModel.CacheCapacityAndClear`: overflow throws and leaves the cache unchanged.
- `SmolLM2_135M.MatchesPyTorchReference`: cached greedy generation matches PyTorch on all
  32 reference tokens of every prompt (raised from 8 now that generation is fast).
- Breaking the cache on purpose (rotating keys by batch index, not accumulating the
  length, reading the wrong cached row) makes these tests fail.

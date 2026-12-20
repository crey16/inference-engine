# Review 06: the KV cache and benchmarking

Read `docs/kv-cache.md` and `docs/benchmarks.md`, then `Model::forward` (the cached
version), `Model::attention` and `Model::generate` in `src/model.cpp`, and `bench_cmd` in
`src/main.cpp`. Search for `REVIEW(` (four new spots, and the updated causal-mask one).

## What to understand
1. **Why caching keys and values is valid** (the causal mask) and why queries are not
   cached.
2. **Prefill versus decode:** what each phase computes, and why decode is limited by memory
   bandwidth rather than arithmetic.
3. **Positions:** why RoPE must use the absolute position when tokens arrive one at a time.
4. **Memory cost** of the cache per token, and how grouped-query attention reduces it.
   Be able to compute it for SmolLM2-1.7B.
5. **Testing an optimization:** results must be identical with and without it.
6. **How the benchmark works:** warm-up, median, separate prefill/decode timing.

## Questions an interviewer could ask
- Walk me through what happens, step by step, when your engine generates the 100th token.
- What is the time complexity of generating n tokens with and without a KV cache?
- How much memory does the KV cache need for a 4,096-token context on your model? What
  limits the maximum batch size on a GPU?
- What are TTFT and TPOT (time per output token), and which does the KV cache improve?
- Your decode is 85x faster. Why does that number depend on the sequence length?
- What is PagedAttention (vLLM) and what problem with KV caches does it solve?

## Try it
- `./build/engine bench models/smollm2-135m --prompt 16 --gen 32 --compare`, then with
  `--prompt 128`. How does the no-cache speed change? The cached speed?
- Compute the cache size for a 2,000-token conversation and check it against the formula.
- In `Model::attention`, pass `t` instead of `pos` to the key's `apply_rope`, run the tests,
  and explain why `CacheInPiecesMatchesWholeSequence` fails. Put it back.

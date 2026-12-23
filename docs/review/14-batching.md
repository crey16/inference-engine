# Review 14: batching and continuous batching

Read `docs/batching.md`, then `Model::run` and `Model::attention` in `src/model.cpp`,
`Sequence` and `Engine::step` / `generate_batch` in `src/engine.cpp`, and `src/scheduler.cpp`.
Search for `REVIEW(` (new spots: `batching`, `sequence-state`, `continuous-batching`; changed:
`parallel-heads`, `api-state`).

## What to understand
1. **Why batching speeds up decode:** one weight read serves B rows. Why the gain stops near
   batch 4 here (memory-bound becomes compute-bound).
2. **Which steps mix rows and which do not:** matrix multiplies, norms and the MLP work row by
   row; attention must use each sequence's own cache and positions.
3. **Why results are bit-identical:** fixed summation order per output, per-row quantization.
4. **State per request:** what lives in `Sequence` and why moving it out of a loop made batching
   possible.
5. **Static vs continuous batching:** why re-forming the batch every step matters when replies
   have different lengths.
6. **The scheduler's threading:** one mutex for the queue, a condition variable to sleep, futures
   and promises to hand results back, and how shutdown avoids hanging.

7. **Prefix caching** (`docs/prefix-cache.md`, `REVIEW(prefix-cache)`): why reusing a prompt's
   start is exact, why one token is always recomputed, and why it helps where batching cannot.

## Questions an interviewer could ask
- What is continuous batching (vLLM, TGI)? How does it differ from static batching?
- Why does batching help decode much more than prefill?
- What limits the batch size? (KV cache memory, latency per request, compute.)
- What is paged attention, and which problem in this design would it solve?
- How would you keep a long prompt from stalling everyone else? (chunked prefill)

## Try it
- `./build/engine bench models/smollm2-1.7b-instruct-q8 --prompt 64 --gen 32 --batch 4`
- Change `max_batch` in a Scheduler test to 1 and see that results are still identical.

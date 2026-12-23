# Review 12: register blocking and what limits prefill and decode

Read "Register blocking for prefill" in `docs/cpu-performance.md`, then `tile`, `tile_rows`,
`linear_range` and `linear` in `src/ops.cpp`. Search for `REVIEW(` (two new spots:
`register-blocking`, `same-order`).

## What to understand
1. **Arithmetic intensity:** multiply-adds per value loaded. Why one dot product at a time
   is load-bound, and how a 2x2 tile halves the loads per multiply-add.
2. **Registers as the innermost cache:** count the NEON registers a 2x2 tile with four
   accumulators uses, and why 4x4 does not fit with four accumulators.
3. **Why floating-point order matters:** (a + b) + c can differ from a + (b + c) in the last
   bits. How the kernel keeps every output's order identical, and what that buys
   (bit-identical prefill/decode, exact KV-cache tests).
4. **What decode needs:** several independent chains (to hide the latency of each
   multiply-add) and one contiguous stream (for the hardware prefetcher). Why each of the
   tried variants was slower.
5. **How the measurements were made fair:** two binaries run back to back under the same
   load, instead of comparing runs made at different times.

## Questions an interviewer could ask
- What is register blocking (or tiling) in a matrix multiply? Why does it help?
- Prefill and decode use the same weights. Why does a change speed one up and slow the other
  down?
- What is FMA latency versus throughput, and why do you need several accumulators?
- You turned down a 5-10% faster kernel. Why? When would you take it?
- How would you go further on prefill (cache blocking over k, packing weights, the AMX matrix
  unit that Apple Accelerate uses)?

## Try it
- In `linear_range`, change `TR, TC` to 1, 1 (one dot product per output, the old code) and
  compare `engine bench --prompt 64 --gen 64` for prefill and decode.
- Break the order on purpose (for example add the accumulators as (0+2)+(1+3)) and run
  `./build/engine_tests --gtest_filter='LinearTiles.*:TinyModel.*'`.

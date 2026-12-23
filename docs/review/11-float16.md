# Review 11: float16 weights

Read `docs/float16.md`, then `half_to_float`, `float_to_half`, `dot_f16`, `linear` and
`weight_row` in `src/ops.cpp`, `WeightRef` in `src/ops.h`, and `tools/convert_model.py`.
Search for `REVIEW(` (three new spots: `float16`, `half-conversion`, `f16-dot`).

## What to understand
1. **The bit layouts** of float32, float16 and bfloat16: sign, exponent, mantissa sizes, and
   what each gives up (range versus precision).
2. **Converting half to float by hand:** re-biasing the exponent, subnormals, infinity/NaN.
   Round to nearest, ties to even, and why plain truncation is wrong.
3. **Why float16 weights speed up decode but not prefill** (memory-bound versus
   compute-bound). Compute the bytes per token for each model.
4. **Why the reference uses rounded weights with float32 math,** and what that lets the test
   prove.
5. **Why SmolLM2 loses almost nothing** (it was trained in bfloat16).
6. **WeightRef:** why the model now holds weight references instead of `float*`, and how that
   prepares for a GPU backend.

## Questions an interviewer could ask
- What are float16, bfloat16 and int8, and when would you use each for inference?
- Your decode got 1.58x faster, not 2x. Why not 2x? How would you find out?
- Why keep the norm weights in float32?
- What is a subnormal number? What happens to weights smaller than float16 can represent?
- How do you verify a lower-precision model? What tolerance, against what reference?
- llama.cpp's float16 was slower than its float32 here. Why might that be, and why is it not
  a fair headline comparison?

## Try it
- `python tools/convert_model.py --in models/smollm2-135m --out models/smollm2-135m-f16`, then
  `./build/engine verify` it against both `reference.bin` files.
- `./build/engine bench models/smollm2-1.7b-instruct-f16 --prompt 64 --gen 64` versus the
  float32 directory, with `--threads 1` and `--threads 6`. Where does the speedup appear?
- Write out the bits of 0.1 in float32, bfloat16 and float16 by hand; check with
  `float_to_half`.

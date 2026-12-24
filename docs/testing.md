# Testing

## Goal
Every change to the engine is checked against an independent answer: hand-computed values
for the small math functions, and PyTorch's outputs for the whole model. The checks run with
one command and finish in well under a second (excluding the real-model test).

## Layers

| Layer | File | Checks against | Time |
|---|---|---|---|
| Unit: math ops | `tests/ops_test.cpp` | values worked out by hand; mathematical properties | ms |
| Unit: loader | `tests/weights_test.cpp` | the tiny fixture's known config; error cases | ms |
| Integration: tiny model | `tests/model_test.cpp` | PyTorch reference in `tests/fixtures/tiny/` | ~10 ms |
| CUDA: each operation, then tiny models | `tests/cuda_test.cpp` | the CPU backend; double precision; PyTorch reference | ~5 s |
| Integration: real model | `tests/real_model_test.cpp` | PyTorch reference for SmolLM2-135M | ~15 s |

The tiny fixture is a random model with the real architecture (including grouped-query
attention) at a few hundred kilobytes, so it lives in git and needs no download. The real
model is not in git; its test skips itself when `models/smollm2-135m/` is missing.

## Two kinds of checks
- **Known values.** `linear` on a 2x3 input, `softmax` of [1, 2, 3], one RoPE rotation by
  angle 1. Inputs are chosen so that the likely bugs (transposed weights, wrong rotation
  sign) give a different answer.
- **Properties.** Facts that must hold for any input: softmax is unchanged by adding a
  constant (so large scores cannot overflow), RoPE preserves length and makes the
  query-key score depend only on the distance between positions, and the causal model's
  output for a prefix equals the first rows of the output for the whole sequence. The last
  one is what the KV cache will rely on.

## Tolerances
Floats are compared with a tolerance, never `==`, because summing in a different order
rounds differently. The pass bound for the model (`kLogitTolerance`, 1e-2, in
`src/verify.h`) is shared by `engine verify` and the tests. The tiny-model test also asserts
a much tighter 1e-4 (current agreement is about 3e-6) so that small regressions show up
before they grow into failures.

## Do the tests catch bugs?
Checked on 2026-12-20 by breaking the code on purpose and confirming that tests fail:

| Bug introduced | Tests that failed |
|---|---|
| softmax without subtracting the max | `Softmax.LargeScoresDoNotOverflow` |
| RoPE rotation with the wrong sign | `Rope.PreservesLength`, `Rope.ScoreDependsOnlyOnRelativePosition`, `TinyModel.MatchesPyTorchReference` |
| RMSNorm without epsilon | `RmsNorm.EpsilonPreventsDivisionByZero`, `TinyModel.MatchesPyTorchReference` |
| attention restricted to the first token | `TinyModel.EarlierPositionsIgnoreLaterTokens`, `TinyModel.MatchesPyTorchReference` |

## Running
```sh
cmake -S . -B build && cmake --build build
ctest --test-dir build                 # everything
ctest --test-dir build -LE slow        # skip the real-model test
./build/engine_tests --gtest_filter='Rope.*'   # one group, with full output
```

## On the GPU
A CUDA build (`-DENGINE_CUDA=ON`) runs the engine, constraint, batching, prefix-cache, server and
real-model suites twice: on the CPU, and with `ENGINE_TEST_DEVICE=cuda` as `gpu/...`.
```sh
ctest --test-dir build-cuda -R 'gpu/|Cuda' -LE slow
```
Twelve mistakes put into the CUDA code on purpose (2026-12-24) were all caught:

| Bug introduced | Caught by (among others) |
|---|---|
| wrong token row, wrong gate sign, wrong rotation sign | the test of that operation |
| RMSNorm without epsilon | `TinyModelsMatchPyTorch`; `Cuda.RmsNorm` after a fix (below) |
| one step missing in a warp reduction | `Cuda.Linear`, `RmsNorm`, `Attention` |
| attention sees one token too many; wrong key/value head; values not stored | `Cuda.Attention` |
| input's low half dropped; rows not scaled | `LinearKeepsAccuracyAtAnyScale` |
| replayed step keeps old inputs; recording's context limit too small | `ReplayedStepsMatchTheCpu` |

After the prefill kernels were rewritten, nine more mistakes were tried. Seven were caught, one cannot
change a result, and one (a softmax maximum that misses the newest token) was not: scores that far apart
never occurred. `Cuda.AttentionWithFarApartScores` now covers it.

The missing epsilon produces NaN, which `Cuda.RmsNorm` did not notice at first: a loop keeping the
largest difference can overwrite NaN with the next number. `max_abs_diff` now stops at the first
NaN, for `engine verify` too.

## Tooling
GoogleTest 1.17.0, downloaded by CMake's FetchContent at configure time and pinned by
SHA-256. Disable with `-DENGINE_BUILD_TESTS=OFF`.

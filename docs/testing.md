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

## Tooling
GoogleTest 1.17.0, downloaded by CMake's FetchContent at configure time and pinned by
SHA-256. Disable with `-DENGINE_BUILD_TESTS=OFF`.

# Review 03: testing numerical code

Read `docs/testing.md`, then `tests/ops_test.cpp` and `tests/model_test.cpp`. Search the
tests and `CMakeLists.txt` for `REVIEW(` (seven spots).

## What to understand
1. **Why floats are compared with a tolerance.** Addition of floats is not associative:
   `(a + b) + c` can differ from `a + (b + c)` in the last bits.
2. **Known-value tests versus property tests.** Which bugs each kind catches and misses.
3. **Choosing inputs that expose bugs.** Why the `linear` test is not square.
4. **The causal property test** and why the KV cache depends on it.
5. **Testing failure paths** (`EXPECT_THROW`) and why it matters more in C++ than in Python.
6. **A test that never failed proves nothing.** How mutation checks (breaking the code on
   purpose) show a test actually guards something.
7. **How the build gets GoogleTest:** FetchContent, pinning by version and hash, `ctest`
   labels.

## Questions an interviewer could ask
- How do you know your engine is correct? Walk me through your test strategy.
- Your logits differ from PyTorch's by 1e-4. Is that a bug? How did you pick the tolerance?
- What is the difference between `EXPECT_*` and `ASSERT_*` in GoogleTest?
- How would you test a KV cache implementation? (Hint: the causal test is half of it.)
- A test passes the first time you run it. What do you do next?

## Try it
- Run `./build/engine_tests --gtest_filter='Rope.*'` and read the output.
- Change `+ eps` in `rmsnorm` (`src/ops.cpp`) to nothing and predict which tests fail
  before running them. Then put it back.
- In `tests/ops_test.cpp`, make the `Linear` test's `W` symmetric and square, then
  transpose the read in `linear()`. Does the test still catch it?
- Find one bug none of the current tests would catch, and write the test.

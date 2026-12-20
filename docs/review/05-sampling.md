# Review 05: sampling

Read `docs/sampling.md`, then `src/sampler.cpp`. Search for `REVIEW(` (six spots, one in
`tests/sampler_test.cpp`).

## What to understand
1. **Logits to probabilities:** softmax, and what temperature does to it mathematically.
2. **Greedy versus sampling:** why greedy repeats itself and sampling does not, and why
   greedy is still what you want for testing.
3. **Top-k versus top-p:** what each removes, and why top-p adapts to how confident the
   model is.
4. **Drawing a sample** from a list of probabilities with one uniform random number.
5. **Reproducibility:** what a seed is, and why `std::uniform_real_distribution` was avoided.
6. **Testing randomness:** exact checks on the distribution, plus one seeded statistical
   test that cannot fail by chance.

## Questions an interviewer could ask
- What happens to the output as temperature goes to 0? To infinity?
- Given probabilities [0.5, 0.3, 0.15, 0.05] and top-p 0.75, which tokens survive and with
  what probabilities?
- Why might you combine top-k and top-p?
- How expensive is sampling compared with the forward pass? Would you optimize it?
- How would you test a function whose output is random?
- How would you add a repetition penalty, and where in the pipeline does it go?

## Try it
- Run the same prompt with `--temp 0.2`, `0.8` and `1.5` and the same `--seed`. Describe the
  difference.
- Work out the top-p example above by hand, then check it against the
  `TopPKeepsSmallestSetReachingP` test.
- Change `/ config_.temperature` to `* config_.temperature` in `sampler.cpp`, predict which
  test fails, run the tests, put it back.

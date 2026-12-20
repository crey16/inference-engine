# Sampling (design doc 05)

## Goal
Choose each next token from the model's logits either greedily (always the most likely
token, reproducible) or at random with the standard controls: temperature, top-k and
top-p. Same settings and seed must give the same text on any machine.

## The pipeline
For one step, given logits for all 49,152 tokens:

1. **Temperature 0?** Return the highest logit (greedy). Nothing else applies.
2. **Top-k** (if k > 0): keep the k highest logits.
3. **Temperature:** probabilities = softmax(logits / T).
4. **Top-p** (if p < 1): sort by probability, keep the shortest prefix whose total
   reaches p. The most likely token always survives.
5. **Renormalize** what is left so it sums to 1.
6. **Draw:** a uniform random number u in [0, 1) picks the token whose slice of the
   cumulative distribution contains u.

This is the same order Hugging Face `generate` uses (temperature, then top-k, then top-p).
Top-k is applied before the temperature here, which gives the same result: dividing by a
positive T does not change which logits are largest.

## Design choices
1. **`distribution()` is separate from `sample()`.** The filtered probabilities can be
   tested exactly against hand-computed values; only one test has to be statistical.
2. **Partial sort for top-k.** `std::partial_sort` orders only the k best of ~49,000
   logits. Without top-k the whole vocabulary is sorted, about 49,000 x 16 comparisons per
   token, which is negligible next to the forward pass (about 270 million operations).
3. **Ties broken by lower token id**, so results never depend on the sort's internal order.
4. **Probabilities in double precision** inside the filter, so the cumulative sums for
   top-p do not drift over thousands of tokens.
5. **Portable randomness.** `std::mt19937_64` produces the same numbers for a seed on every
   platform, but `std::uniform_real_distribution` is implementation-defined, so the
   conversion to [0, 1) is done by hand (top 53 bits / 2^53).
6. **Greedy is the default in the CLI**, so `engine generate` without options is
   reproducible and matches `verify`. With `--temp` and no `--seed`, a random seed is chosen
   and printed so a run can be repeated.
7. **`generate_greedy` is now `generate` with a temperature-0 sampler**, so there is one
   generation loop.

## Usage
```sh
./build/engine generate models/smollm2-135m "Once upon a time" 40                 # greedy
./build/engine generate models/smollm2-135m "Once upon a time" 40 --temp 0.8 --top-p 0.9
./build/engine generate models/smollm2-135m "Once upon a time" 40 --temp 0.8 --top-k 40 --seed 7
```

## Verified by
- `tests/sampler_test.cpp`: exact distributions for temperature, top-k, top-p and their
  combination; frequencies over 200,000 seeded draws within 0.005 of the target; filtered
  tokens never chosen; same seed gives the same sequence; invalid settings rejected.
- `tests/model_test.cpp`: temperature 0 gives exactly the greedy output; seeded sampling
  through the model is reproducible.
- A one-off comparison (2026-12-20) with Hugging Face's `TemperatureLogitsWarper`,
  `TopKLogitsWarper` and `TopPLogitsWarper` on 140 random logit vectors and 7 settings: the
  same tokens survived every time, and probabilities differed by at most 2.3e-7.
- Breaking the code on purpose (multiplying by T, dropping the token that crosses p, always
  picking the top candidate, keeping the worst k) makes these tests fail.

## Not included
Repetition penalty, min-p and beam search. Greedy decoding on a 135M model repeats itself
quickly; a repetition penalty is the usual fix and can be added as one more step before
the softmax.

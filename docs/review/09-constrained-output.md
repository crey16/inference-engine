# Review 09: constrained output

Read `docs/constrained-output.md`, then `src/constraint.h`, `src/constraint.cpp`, the
constraint parts of `Engine::generate` in `src/engine.cpp`, and the masking lines in
`Sampler::distribution` (`src/sampler.cpp`). Search for `REVIEW(` (three new spots: `trie`,
`logit-masking`, `masking`). Then read `tools/make_constraint_reference.py`.

## What to understand
1. **What a trie is** and why it makes "which tokens are allowed now?" a lookup of one
   node's children. Why the children are kept sorted (`std::lower_bound`).
2. **Logit masking:** why setting a logit to minus infinity gives probability exactly 0, and
   why masking happens before temperature/top-k/top-p.
3. **Prefix choices:** why end-of-text is allowed at the end of " raise 6" when " raise 60"
   also exists, and who decides whether to stop.
4. **Tokenization matters:** why " call" and "call" are different tokens, and why the
   leading space belongs in the choice.
5. **Greedy token-by-token choice versus scoring whole choices:** when they can disagree.
6. **The reference check:** why the script loads the model from `model.bin` instead of
   rebuilding it, and how the round-trip check proves the load is exact.

## Questions an interviewer could ask
- How would you make an LLM always output valid JSON, or one of a set of labels? What does
  your engine do, and how do libraries like Outlines or llama.cpp grammars generalize it?
- What is the cost of masking per step? Could it become a bottleneck with a 128k
  vocabulary, and how would you avoid copying all the logits?
- Your choices are " raise 6" and " raise 60". Walk through generation token by token.
- The model would rather write "I think I'll call". What happens?
- Could greedy token-by-token selection pick a choice whose total probability is lower than
  another's? Give an example.
- How did you check your implementation against Hugging Face?

## Try it
- `./build/engine generate models/smollm2-135m "Player action:" --choice " fold" --choice " call" --choice " raise 6" --choice " raise 12"`,
  then the same with `--temp 1.5 --seed N` for several N. Which choices come up?
- Remove the leading spaces from the choices. Does the answer change? Use
  `engine tokenize` to see why.
- Add a case to `SMOL_CASES` in `tools/make_constraint_reference.py`, rerun it, and run the
  slow test.

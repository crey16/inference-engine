# Constrained output (design doc 09)

## Goal
Make the model answer with exactly one of a fixed list of strings, for example
`[" fold", " call", " raise 6", " raise 12"]`. The application builds the list (only it knows
which answers are legal); the engine guarantees the output is one of them, and the model's own
preferences decide which. Free-form text is never parsed, so the answer can never be invalid.

```cpp
engine::GenerateRequest req;
req.prompt = "Player action:";
req.choices = {" fold", " call", " raise 6", " raise 12"};
engine::GenerateResult r = eng.generate(req);   // r.choice == 1, r.text == " call"
```
From the command line: `engine generate <dir> "Player action:" --choice " fold" --choice " call"`.

## How it works
1. **Tokenize each choice** with the model's tokenizer. Each choice is tokenized on its own,
   so a leading space belongs in the choice: after "Player action:" the model writes " call"
   (one token with the space), not "call".
2. **Build a token trie** (`src/constraint.h`): one node per distinct prefix. Choices that
   start alike share nodes, so the allowed tokens at any point are the current node's
   children.
3. **Mask the logits** at every step: copy the scores, set every token that is not a child to
   minus infinity, then sample as usual. Probability exp(-inf) = 0, so forbidden tokens can
   never be picked. The sampler drops them explicitly too (`REVIEW(masking)`), so the rounding
   fallback in `sample()` cannot return one.
4. **Stop when a choice is complete.** If the completed choice is also the start of a longer
   one (" raise 6" and " raise 60"), end-of-text is added to the allowed tokens and the model
   decides whether to stop there or continue.

## Design decisions
- **Mask before temperature, top-k and top-p** (Hugging Face's order: logits processors, then
  warpers). Sampling settings still work on the allowed tokens. Greedy picks the allowed
  token with the highest score.
- **Only each choice's standard tokenization is allowed.** The model could in principle spell
  " call" as " c" + "all"; those paths are forbidden. Hugging Face's
  `prefix_allowed_tokens_fn` used with a trie does the same, and it keeps the trie small.
- **The model picks token by token, greedily.** It does not compare whole choices by total
  probability. For poker actions this is normally fine. Scoring every choice in full would
  need one forward pass per choice; that is a possible later option.
- **`max_tokens` is ignored** with choices: the limit is the longest choice, so a choice is
  never cut off.
- **Choices may not contain end-of-text or ids outside the model's vocabulary** (checked).
- **A general hook was not added.** Masking lives in `Engine::generate`. If a second kind
  of constraint appears (JSON, number ranges), the trie becomes one implementation of a small
  interface: given the tokens so far, which tokens are allowed.

## Reference check
`tools/make_constraint_reference.py` runs Hugging Face `generate(..., do_sample=False,
prefix_allowed_tokens_fn=...)` with the same trie. To be sure Python runs exactly the C++
weights, it loads them from the engine's own `model.bin` (`load_model` in
`tools/export_weights.py`). Loading the tiny fixture and exporting it again gives a
byte-identical file, and PyTorch then reproduces the stored greedy tokens. (Rebuilding the tiny
model from its seeds did not give identical bytes with today's library versions, which is
why the loader exists.)

## Tests (`tests/constraint_test.cpp`, plus one slow test)
| Test | Checks |
|---|---|
| `ChoiceConstraint.*` | Allowed tokens at each step, choices in any order, a choice that is a prefix of another, bad input |
| `SamplerMasking.MaskedTokensAreNeverCandidates` | Masked tokens never appear, even with top-k larger than the allowed set, over 2,000 seeded draws |
| `ConstrainedEngine.MatchesHuggingFaceOnTinyModel` | 36 cases (12 choice sets x 3 prompts) equal Hugging Face's constrained greedy tokens and choice |
| `SmolLM2_135M.ConstrainedOutputMatchesHuggingFace` (slow) | 10 text prompts with text choices through the C++ tokenizer, including leading spaces, digits, a prefix chain (" raise 6"/" raise 60"/" raise 600") and "café" |
| `ConstrainedEngine.OutputIsAlwaysAChoice` | 1,000 runs over temperatures 0 to 10, top-k and top-p: always exactly one choice, and every choice occurs |
| `StreamsTheChoice`, `RejectsBadChoices`, `IgnoresMaxTokens` | Streaming, invalid choices, the step limit |

**Mutation checks (2026-12-23), all caught:** no masking, end-of-text never allowed at a
choice end, end-of-text always allowed, sampler keeps masked tokens, no stop at a finished
choice, trie children not kept sorted, wrong choice index. Unconstrained output is unchanged
(byte-identical sampled runs before and after the sampler change; `engine verify` passes).

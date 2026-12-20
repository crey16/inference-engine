# Review 04: the tokenizer

Read `docs/tokenizer.md`, then `src/tokenizer.cpp` and `src/unicode.cpp`. Search for
`REVIEW(` (seven spots, including one in `tests/tokenizer_test.cpp`).

## What to understand
1. **Why models use subword tokens** instead of whole words or single characters (vocabulary
   size versus sequence length; no out-of-vocabulary words).
2. **UTF-8:** how a character becomes 1 to 4 bytes, and why "byte-level" BPE can encode
   any text at all.
3. **The three stages:** special tokens, pre-tokenization, BPE merges. What each does and
   why the order matters.
4. **The pre-tokenizer pattern**, alternative by alternative, and the whitespace rule.
5. **BPE by rank:** why the lowest-ranked pair merges first, and what "rank" means
   (the order merges were learned in training).
6. **Why the exporter converts the vocabulary to real bytes**, and what GPT-2's
   byte-to-unicode table was for.
7. **Streaming decode:** why printing token by token needs `complete_utf8_prefix`.

## Questions an interviewer could ask
- How does BPE training produce the merge list, and how is encoding related to it?
- Why does " world" (with the space) get its own token, separate from "world"?
- Your tokenizer must match Hugging Face exactly. How did you test that?
- What is the time complexity of your encoder? How would you make it faster?
- What happens with an emoji? With text in a script the model rarely saw?
- Why does SmolLM2 split "2026" into four tokens? What does that mean for arithmetic?
- What would break if you ran the BPE merges on the whole text without pre-tokenizing?

## Try it
- `./build/engine tokenize models/smollm2-135m/tokenizer.bin "your text"` on English, code,
  another language and emoji. Which use the most tokens per character?
- Predict the pieces for `"I've  got  3 cats!!"`, then check with the `PreTokenize` tests'
  style or by adding a test.
- Delete the line `if (end < n && end - i >= 2) --end;` and run the tests. Read the
  failure message and explain it. Put it back.
- `./build/engine generate models/smollm2-135m "Once upon a time" 20` and note the
  tokens/s. That is the "before" number for the KV cache.

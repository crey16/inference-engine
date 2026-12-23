# Review 10: the instruct model, chat format and the tokenizer's digit step

Read `docs/instruct-model.md` and the new "The digit step" section of `docs/tokenizer.md`,
then `src/chat.cpp`, `pre_tokenize` in `src/tokenizer.cpp`, and `tools/make_chat_cases.py`.
Search for `REVIEW(` (two new spots: `chat-template`, `split-digits`).

## What to understand
1. **Base versus instruct models,** and why an instruct model needs its exact chat format.
2. **What `<|im_end|>` does:** the model's end-of-text, so a reply stops by itself.
3. **Why nothing in the engine changed for a 13x larger model:** every size comes from the
   file. What did change: memory (6.85 GB), speed, and error size.
4. **Bandwidth:** compute the bytes read per decoded token for 1.7B in float32, and the
   bandwidth used at 25 tokens/s. Why the lead over llama.cpp shrinks on the bigger model.
5. **The digit step:** what it does, why it changes whitespace tokens like `" \n"`, and how
   it was missed (the reference itself was wrong).
6. **Special-token injection:** why text containing `<|im_start|>` in a user message is a
   risk, and what an application should do.

## Questions an interviewer could ask
- What is a chat template, and what goes wrong if you get it slightly wrong?
- Your test passed against Hugging Face, yet the tokenizer was wrong. How? What did you
  change so it cannot happen again?
- How much memory does a 1.7B model need in float32, float16 and int8? Where does the KV
  cache come in?
- Decode is 25 tokens/s. What limits it? What would you do to make it 2x faster?
- How would you stop a user from injecting `<|im_start|>system` into a prompt?

## Try it
- `./build/engine generate models/smollm2-1.7b-instruct "Explain a KV cache in two sentences." 80 --chat`
- Same prompt without `--chat`. How does the answer change?
- `./build/engine tokenize models/smollm2-1.7b-instruct/tokenizer.bin "pot 1500, ½ bet"`
  and compare with `pre_tokenize` by hand.
- `tools/bench_vs_llamacpp.sh 8 models/gguf/smollm2-1.7b-instruct-f32.gguf models/smollm2-1.7b-instruct`

# Library API (design doc 08)

## Goal
Give other programs one small, stable way to use the engine: load a model once, then send
generation requests. The command-line tool, a future HTTP server and, through that server,
applications such as a poker game all go through it. The engine knows nothing about any
application: callers send text and settings and get text back.

## The API (`src/engine.h`)
```cpp
engine::Engine eng("models/smollm2-135m");          // model.bin + tokenizer.bin

engine::GenerateRequest req;
req.prompt = "The capital of France is";
req.max_tokens = 40;
req.sampling.temperature = 0.7f;                    // 0 = greedy (the default)
req.stop = {"\n\n"};
req.on_text = [](const std::string& piece) { std::cout << piece; return true; };

engine::GenerateResult r = eng.generate(req);
// r.text, r.ids, r.prompt_ids, r.finish, r.prefill_seconds, r.decode_seconds
```

- **`Engine`** owns the memory-mapped weights, the model and the tokenizer.
- **`GenerateRequest`** holds everything one request needs. `prompt_ids` can replace
  `prompt` for callers that tokenize themselves (the tests do, for the tiny model).
- **`GenerateResult`** gives the text, the token ids, why it stopped (`length`,
  `end_of_text`, `stop_string`, `cancelled`) and the time to first token (prefill) versus
  the rest (decode).

## Design decisions
**Per-request state lives inside the request's call.** The KV cache, sampler and token list
are local variables of `generate`. Nothing about one request is stored in the `Engine`. This
is what batching (milestone 13) needs: each sequence in a batch has its own cache, and the
weights are shared.

**One request runs at a time.** The thread pool that the math runs on serves one caller at
a time (`ThreadPool::parallel_for` is not reentrant). So `generate` takes a mutex: calls
from several threads queue up instead of corrupting each other.
`EngineApi.ConcurrentCallsGiveSameResults` checks that the results match running each
request alone. Without the lock, ThreadSanitizer reports data races in `parallel_for` and
the test aborts (checked on 2026-12-23). Truly concurrent requests are the job of batching:
one forward pass over several sequences.

**Stop strings can span tokens.** "\n\n" often arrives as two "\n" tokens. After each token
the engine searches the new bytes plus the `longest_stop - 1` bytes before them. The stop
string is not part of the result.

**Streaming never shows text that might be taken back.** Pieces passed to `on_text` exclude:
- the end of a multi-byte UTF-8 character that has not fully arrived (a token can end in
  the middle of an emoji), using `complete_utf8_prefix`;
- the last `longest_stop - 1` bytes, which might be the start of a stop string the next
  token completes.

Held-back bytes are sent when generation ends. The pieces concatenate to `result.text`.
(If the callback cancels, `result.text` may hold a few bytes that were never sent.)

**End-of-text** stops generation by default and is not included in `ids` or `text`;
`stop_at_eos = false` turns that off (the PyTorch reference runs never stop early).

**What stayed out of the API.** `engine bench` still calls `Model` directly. It measures
the model with and without the KV cache (`--compare`), which is an internal switch rather
than something a caller should choose. Constrained output (milestone 10) will add a field to
`GenerateRequest`.

## Tests (`tests/engine_test.cpp`, plus one slow test)
| Test | Checks |
|---|---|
| `GreedyMatchesPyTorchReference` | API greedy tokens equal PyTorch's, tiny model |
| `SmolLM2_135M.EngineApiMatchesPyTorchGreedy` (slow) | Same on the real model, 32 tokens per prompt; streaming on an emoji prompt |
| `SameTokensAsModelGenerate` | Same tokens as `Model::generate`, with random sampling |
| `StreamedPiecesAddUpToText` | Pieces concatenate to the text; text equals the tokens' bytes |
| `PiecesNeverSplitACharacter` | No piece boundary inside a valid UTF-8 character (and the test confirms tokens did end mid-character) |
| `StopStringSplitAcrossTokens` | Stop strings built across a token boundary end generation, are excluded and never streamed |
| `EarliestOfSeveralStopStringsWins` | With several stop strings, the first occurrence wins |
| `StopsAtEndOfText` | Stops at end-of-text, which is excluded (and the test confirms it was sampled) |
| `CallbackCanCancel` | Returning false from the callback stops generation |
| `TextPromptIsTokenized`, `RejectsBadRequests` | Text prompts, empty prompt, empty stop string, too long, bad token id |
| `ConcurrentCallsGiveSameResults` | Four threads at once, with the thread pool on, give the same results as running alone |

**Mutation checks (2026-12-23), all caught:** no stop-string hold-back, no UTF-8 hold-back,
stop search limited to the new bytes, stop string left in the text, end-of-text added to
the ids, cancellation ignored. Removing the lock was caught by ThreadSanitizer.

The command-line `generate` was switched to the API with byte-identical output to before
on three prompts, greedy and sampled.

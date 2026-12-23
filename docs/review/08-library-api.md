# Review 08: the library API

Read `docs/library-api.md`, then `src/engine.h`, `Engine::generate` in `src/engine.cpp`, and
`generate_cmd` in `src/main.cpp`. Search for `REVIEW(` (three new spots: `api-state`,
`member-init-order`, `stop-strings`).

## What to understand
1. **Why the request's state lives in local variables** (KV cache, sampler, token list) and
   why that matters for batching and a server.
2. **Why `generate` takes a mutex** even though it is `const`: the shared thread pool.
   What `mutable` means on `run_mutex_`. What happens if `on_text` calls `generate`.
3. **Member initialization order:** members are built in declaration order, so `weights_`
   comes before `model_`, which points into it.
4. **Stop strings across tokens:** why the search starts `longest_stop - 1` bytes before the
   new token.
5. **Streaming hold-back:** the two reasons bytes are held back (partial UTF-8 character,
   possible start of a stop string), and why printed text cannot be taken back.
6. **Testing:** why some tests count that the case actually happened ("test proves
   nothing" checks), and why the concurrency test had to turn the thread pool on. The first
   version did not, and passed even without the lock.

## Questions an interviewer could ask
- Your engine is used by a web server. Two users send prompts at the same moment. What
  happens, step by step? How would you make them run together instead of queuing?
- How do you implement stop sequences in a streaming API without ever sending the stop
  sequence to the user?
- A token ends halfway through an emoji. What does your streaming code do?
- What is the difference between time to first token and decode speed, and why does the API
  report them separately?
- Why is the KV cache owned by the request and not by the engine?
- What is a data race? How did you show that the lock is needed?

## Try it
- `./build/engine generate models/smollm2-135m "The capital of France is" 60 --stop '\n\n'`,
  then with `--stop "."`. Check the "stopped:" reason printed at the end.
- Remove the `lock_guard` line in `Engine::generate`, then build with ThreadSanitizer:
  `cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -g -O1"`
  and `cmake --build build-tsan`, and run
  `./build-tsan/engine_tests --gtest_filter='EngineApi.Concurrent*'`. Read the race report.
  Put the line back.
- Write a tiny program that creates an `Engine` and asks it two questions in a row.

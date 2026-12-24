# The CUDA backend

Runs float32 and float16 models on an NVIDIA GPU (built for the RTX 3070, compute capability
8.6). Same results as the CPU and PyTorch within rounding. No external math library: every
kernel is in `src/cuda/kernels.cu`.

```sh
cmake -S . -B build-cuda -DENGINE_CUDA=ON && cmake --build build-cuda -j
./build-cuda/engine verify  models/smollm2-1.7b-instruct-f16/{model,reference}.bin --device cuda
./build-cuda/engine bench   models/smollm2-1.7b-instruct-f16 --device cuda
```

| File | Contents |
|---|---|
| `src/backend.h` | the interface the model calls (`docs/backend.md`) |
| `src/cuda/cuda_backend.cpp` | memory, uploads, recording and replaying steps |
| `src/cuda/kernels.cu` | the kernels |
| `tests/cuda_test.cpp` | every operation against the CPU, then whole models |

## What happens in a forward pass
Weights are copied to the GPU once. The KV cache and all intermediate tensors live there. Per
step, a few numbers go in (token ids, positions, addresses of the caches) and the logits
(49,152 floats) come out for the CPU sampler.

All work goes through one *stream*, a queue that runs in order. That one rule makes the rest
simple: freed memory can be reused at once (whatever reuses it runs later), and only
`download` ever waits.

## Kernels
- **Elementwise** (`embed`, `add`, `silu_mul`, `rope`): one thread per number.
- **`rmsnorm`**: one block per token; the sum of squares is reduced within warps by shuffles,
  then across warps through shared memory.
- **`linear`, 1 to 8 tokens** (decode): one warp per output. Its 32 lanes read consecutive
  weights, so reads are fully coalesced. With several sequences each weight is read once and
  used for all of them.
- **`linear`, 9 or more tokens** (prefill): tensor cores, below.
- **`attention`**: stores the new keys and values, then one block per (head, up to 4 tokens) computes
  scores, softmax and the weighted sum of values. Scores are kept in shared memory, which
  limits the context: 8,192 tokens when generating, which is also SmolLM2's own limit.

## Attention
Scores, softmax and weighted values in one kernel, with the scores in shared memory. In a prompt
one block handles 4 tokens and uses every key and value it reads for all of them. In decode there
is one token but few blocks (one per head), so each gets 1,024 threads.

What made the difference was where small arrays live. An array inside a kernel stays in registers
only if all its indexes are known when compiling. With loops up to a run-time bound (`hd`, the
number of tokens) the compiler moved them to "local" memory, which is ordinary GPU memory. Constant
bounds with a test inside fixed it. Milliseconds for one layer, 512-token prompt:

| Version | 1.7B (32 heads) | 135M (9 heads) |
|---|---|---|
| Run-time loop bounds, 1 token per block | 3.4-3.7 | 1.7 |
| Run-time loop bounds, 4 tokens | 3.3 | 0.78 |
| Constant bounds, 1 token | 2.1 | 0.53 |
| **Constant bounds, 4 tokens (used)** | **1.2** | **0.37** |
| Constant bounds, 8 tokens | 1.5 | 0.45 |

Also tried and dropped: a one-pass version with a running softmax (slower), and fetching several
keys ahead in decode (helped only while the arrays were in slow memory).

## Prefill on the tensor cores
A tensor core multiplies two 16 x 16 tiles in one instruction, but only takes float16 inputs.
Three problems had to be solved.

1. **Inputs are float32.** Rounding them to float16 would lose accuracy. Each value is split
   into two halves, `hi = half(x)` and `lo = half(x - hi)`, about 22 bits together, and both are
   multiplied. Each row is first scaled by a power of two so that nothing overflows float16.
2. **Its sums are rounded toward zero.** The first version was within the model tolerance, but
   the test against double precision failed by 10 times, with *every* error in the same
   direction. A biased error grows with the length of the sum. Now the tensor core only sums 16
   inputs at a time, and ordinary float32 additions do the rest, in two levels. Worst error for
   8,192 inputs: 8.9e-5, against 1.2e-3 for the CPU's one-by-one sum of values of the same size.
3. **Waiting was the limit, not multiplying.** Each block copies a stage of weights and tokens
   (64 outputs, 64 tokens, 32 inputs) into shared memory, where all its warps use it. That alone was
   slower, because every warp waited for every copy. Requesting the next stage *before* computing the
   current one hides the wait.

Measured on 512 tokens x 2,048 -> 8,192, all with the same error unless noted:

| Version | TFLOP/s |
|---|---|
| Each warp reads GPU memory itself, 32 tokens per block (previous version) | 10.4-11.5 |
| Stages in shared memory, load then compute | 7.8 |
| **Stages, next one requested ahead (used)** | **14.0-15.4** |
| same, up to 256 inputs summed in the tensor core (5 times the error) | 16.2 |
| cuBLAS, inputs rounded to float16 (one multiplication instead of two) | 33-37 |

cuBLAS is used only in this measurement, never in the engine. It does half the multiplications, because it
does not keep the `lo` part.

## Compared with llama.cpp
`tools/bench_cuda.sh`, RTX 3070 under WSL2, float16 weights, 512-token prompt, 128 generated,
2026-12-24, llama.cpp b3c4781. Tokens per second, median (range) of 3 rounds for 1.7B and 5 for
135M, the programs taking turns:

| | 1.7B prefill | 1.7B decode | 135M prefill | 135M decode |
|---|---|---|---|---|
| **This engine** | 3,003 (2,136-3,140) | **76.0 (75.5-80.8)** | 19,531 (19,225-20,185) | **464 (420-467)** |
| llama.cpp | 6,097 (5,876-7,971) | 74.9 (74.3-77.9) | 32,407 (31,902-33,811) | 422 (419-426) |
| llama.cpp, flash attention | **9,609 (9,574-9,659)** | 63.8 (62.9-64.0) | 31,107 (29,209-47,100) | 394 (388-399) |

- **Decode** is level with llama.cpp on 1.7B and about 10% faster on 135M. For 1.7B the memory
  bandwidth allows at most about 130 tokens/s (448 GB/s over 3.42 GB).
- **Prefill** is 3.2 times slower on 1.7B and 1.6 times on 135M. Part of that is a choice: inputs
  keep about 22 bits here and 11 in llama.cpp.
- Early in the day both engines' prefill varied by up to 2 times between runs, so differences below
  about 20% there mean little.

## Recorded steps (CUDA graphs)
Under WSL2 one kernel launch costs about 10 microseconds, and a token takes about 500 launches on
SmolLM2-135M. That was more time than the math. A CUDA graph records the launches once and
replays them with one call: measured 1.2 to 1.8 microseconds per kernel.

A recording freezes every argument. So what changes from step to step is not an argument: the
kernels read ids, positions and cache addresses from a small block of GPU memory at a fixed
address, which is overwritten before each replay. One recording therefore serves all sequences
with the same batch size. Recordings are made per (batch size, context limit rounded up to a
power of two), and only for steps where every sequence feeds one token; prompts have varying
lengths and run directly.

The recording's temporary tensors come from a memory pool of its own. If they came from the
shared one, a KV cache created later could be given the same memory and be overwritten by the
next replay.

## Testing
- Each operation on random inputs against the CPU; `linear` against double precision, because
  the CPU's float32 sum is the less accurate of the two.
- Shapes that are not multiples of a block, warp or tile; rows of sizes 1e-20 to 1e20 in one
  matrix; caches filled with huge numbers beyond the sequence, so one read too far shows.
- Replayed steps with changing batches and other work in between.
- The engine, constraint, batching, prefix-cache and server suites run a second time on the GPU
  (`ctest` names them `gpu/...`), as do the real-model tests.
- Deliberate mistakes (a wrong causal mask, a missing reduction step, a stale step, no `lo`
  part, ...): 21 in all. 19 were caught at once. One cannot change a result (it reads numbers that are
  multiplied by zero). One led to a new test, `AttentionWithFarApartScores`. Another showed that the
  comparison in `verify` could miss a NaN; fixed.

## Limits
- One GPU, float32 and float16 weights only. 8-bit and 4-bit models run on the CPU.
- The weights and KV cache must fit in GPU memory (1.7B float16: 3.4 GB plus 0.4 MB per token of
  context).

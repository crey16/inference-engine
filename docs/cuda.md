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
- **`attention`**: stores the new keys and values, then one block per (head, token) computes
  scores, softmax and the weighted sum of values. Scores are kept in shared memory, which
  limits the context to about 12,000 tokens (SmolLM2's limit is 8,192).

## Attention: two shapes of the same kernel
A read from GPU memory takes hundreds of cycles. In decode there are only as many blocks as
heads (9 or 32), too few to hide that wait, so each block has 1,024 threads and each warp
requests four keys before using the first. In prefill thousands of blocks take turns; there the
plain version (256 threads, one key at a time) is better. 512-token prompt, 128 generated,
float16, tokens per second, 3 to 4 alternating runs of each build:

| Version | 1.7B prefill | 1.7B decode | 135M decode |
|---|---|---|---|
| Plain everywhere | 1,789-2,163 | 66-67 | 173-189 |
| One pass with a running softmax, 8 tokens per read | 713-793 | 71-72 | 328-351 |
| Ahead for decode, block size read at run time | 1,500-1,647 | 76-78 | 350-357 |
| **Ahead for decode, block size a template constant (used)** | **1,558-2,128** | **73-78** | **326-359** |

The one-pass version reads memory half as often, but needs so many registers in prefill that few
blocks fit. Prefill timings vary a lot between runs on this machine (135M: 6,500 to 16,500), so
small prefill differences here mean nothing.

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
3. **Loading was the limit, not multiplying.** Measured on 512 tokens x 2,048 -> 8,192:

| Version | TFLOP/s |
|---|---|
| Split in every block, 64 tokens per block | 7.1 |
| Split once per matrix, 64 tokens | 6.5 |
| + each tile stored contiguously, 64 tokens | 7.9 |
| same, 128 tokens | 5.2 |
| **same, 32 tokens (used)** | **10.8** |
| 64 tokens, one-level sums (3 times the error) | 11.9 |

Fewer tokens per block means fewer registers per thread, so more blocks fit on a processor and
one can work while another waits for memory.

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
- Twelve deliberate mistakes (a wrong causal mask, a missing reduction step, a stale step, no `lo`
  part, ...) were each caught by at least one test. One of them showed that the comparison in
  `verify` could miss a NaN; fixed.

## Limits
- One GPU, float32 and float16 weights only. 8-bit and 4-bit models run on the CPU.
- The weights and KV cache must fit in GPU memory (1.7B float16: 3.4 GB plus 0.4 MB per token of
  context).

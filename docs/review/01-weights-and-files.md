# Review 01: weight files, mmap and pointers

Read `src/weights.h`, `src/weights.cpp` and `docs/weight-format.md`, then answer these
without looking. Search the code for `REVIEW(` to find the spots that matter most.

## What to understand
1. **What a model file is.** A config plus a list of named arrays of floats. Nothing else.
2. **mmap.** The file is mapped into memory, not read into a buffer. Know what that means
   for load time and for memory use when two processes load the same model.
3. **Views versus ownership.** `TensorView` points into memory it does not own.
   `WeightFile` owns the mapping and releases it in its destructor.
4. **Why the header is read with memcpy** and the tensor data is not.

## Questions an interviewer could ask
- How does your engine load weights, and why is it fast?
- What happens if a `TensorView` is used after its `WeightFile` is destroyed?
- Why is `WeightFile` not copyable? What would go wrong if it were?
- Why are tensors aligned to 64 bytes in the file?
- A linear layer's weight has shape `[out, in]`. Write the loop that computes `y = W x`.
- What does the loader check before trusting an offset from the file, and why does that
  matter?

## Try it
- Change one field's type in `ModelConfig` (say `uint32_t` to `uint64_t`) and rebuild.
  Explain the compile error.
- Truncate a model file (`head -c 1000 model.bin > bad.bin`) and run `engine inspect` on it.
  Find the line of code that produced the error message.

## When done
Write a short explanation of mmap and of view-versus-owner in your own words in the vault.

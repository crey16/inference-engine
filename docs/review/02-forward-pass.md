# Review 02: the forward pass and attention

Read `src/tensor.h`, `src/ops.cpp` and `src/model.cpp`. Search for `REVIEW(` (eight spots).
Suggested companion: Karpathy's "Let's build GPT" video, which builds the same thing in Python.

## What to understand
1. **Shapes.** At every line of `Model::forward`, know the rows and columns of the matrix.
   Rows are token positions; columns are features.
2. **A linear layer is dot products.** And the count of multiply-adds is the model's cost.
3. **Attention's four steps:** project to query/key/value, score, softmax, weighted average.
4. **The causal mask** and why it means earlier tokens' results never change.
5. **RoPE:** how position gets in, and why rotating both query and key encodes distance.
6. **Residual connections and RMSNorm:** what `h += block(norm(h))` does.
7. **Logits:** what the final matrix means and how greedy decoding uses it.

## Questions an interviewer could ask
- Walk me through what happens to the prompt "The capital of France is" in your engine.
- What are the shapes of q, k and v for SmolLM2-135M with a 10-token prompt? (Hidden 576,
  9 heads, 3 key/value heads.)
- Why divide the attention scores by sqrt(head_dim)?
- Why subtract the max inside softmax?
- What is grouped-query attention and what does it save?
- Your generation loop reruns the whole sequence per token. What is the cost of generating
  n tokens that way, and which intermediate values are being recomputed needlessly?
- How do you know your implementation is correct? What tolerance, and why not exact equality?

## Try it
- Break one thing at a time and watch `engine verify` localize it through the per-layer
  hidden-state diffs: remove the causal mask (loop `s` to `T`), skip RoPE on the keys,
  drop the `sqrt` in the attention scale.
- By hand, compute attention for 2 tokens, 1 head, head_dim 2, with made-up numbers.

## When done
Write the forward pass from memory as pseudocode in the vault, with shapes.

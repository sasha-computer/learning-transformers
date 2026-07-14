# Assignment 05: Attention Output

## Goal

Use the attention weights to produce contextualized embeddings. This is where the "V" in QKV finally gets used.

## Background

In the 3B1B video, Grant describes the final step of a single attention head:

1. You've computed the attention pattern (softmax of Q·Kᵀ), a grid of weights telling you how relevant each token is to every other token.
2. You project every embedding through the **value matrix** to get value vectors.
3. For each token, you take a **weighted sum** of all the value vectors, using the attention weights.
4. This produces a "delta-e", a change to add to the original embedding.

As Grant puts it: *"the way to actually update the embedding... you add together all of these rescaled values in the column, producing a change that you want to add, and then you add that to the original embedding."*

### The value matrix factoring

The video explains an important detail: the value map is **factored into two matrices**:

- **Value down** (W_V): maps from `d_embed` to `d_qkv` (small space). This is what people usually call "the value matrix"
- **Value up** (W_O): maps from `d_qkv` back to `d_embed` (large space). Often called "the output matrix"

This keeps the parameter count low (same as Q and K) while still producing a full-dimensional update. In linear algebra terms, this constrains the value map to be **low-rank**.

### The residual connection

The output of attention is **added** to the original embedding:

```
new_embedding = original_embedding + attention_output
```

This is a **residual connection**: it lets the original information flow through unchanged, with attention providing a *correction* on top.

## What to implement

### `attention_output(attention_weights, V)`

Takes:
- `attention_weights`: shape `(seq_len, seq_len)`, the softmax output from assignment 04
- `V`: shape `(seq_len, d_qkv)`, value vectors

Returns: `(seq_len, d_qkv)`, weighted sum of values for each token.

This is a single matrix multiply: `attention_weights @ V`.

### `single_head_attention(embeddings, W_Q, W_K, W_V, W_O, mask=True)`

The complete single-head attention. Puts together everything from assignments 02-05:

1. Project to Q, K, V: `Q = embeddings @ W_Q`, etc.
2. Compute scaled scores: `Q @ K.T / sqrt(d_qkv)`
3. Apply causal mask if `mask=True`
4. Softmax along rows (axis=1)
5. Compute attention output: `attention_weights @ V`
6. Project back up: `output = attention_output @ W_O` (shape `seq_len, d_embed`)
7. Add residual: `result = embeddings + output`

Returns the refined embeddings of shape `(seq_len, d_embed)`.

## What to print

1. The attention weights matrix, the full `(seq_len, seq_len)` grid
2. The value vectors, `V` matrix, shape `(seq_len, d_qkv)`
3. The attention output before W_O, `attention_weights @ V`, shape `(seq_len, d_qkv)`
4. The final delta-e, after projecting through W_O, shape `(seq_len, d_embed)`
5. The original embeddings vs. refined embeddings, see how they changed
6. Print the difference (delta), this is what attention added

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

This is the complete attention mechanism in one function. The attention weights decide *what* to mix, the value vectors provide *what to add*, and W_O projects it back to embedding space. The residual connection preserves the original meaning; attention only adds context on top.

Everything in assignment 06 (multi-head) is just running this function N times in parallel with different weights and summing the results.

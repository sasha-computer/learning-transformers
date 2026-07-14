# Assignment 08: Complete Transformer Block

## Goal

Assemble everything into a complete transformer block: multi-head attention + feed-forward network + residual connections + layer normalization.

## Background

The 3B1B video explains that a transformer combines attention *and* MLP blocks, repeated many times. GPT-3 has 96 layers. Each layer consists of:

1. **Multi-head attention** (assignments 05-06): mixes information *across* tokens
2. **Feed-forward network (MLP)**: processes information *within* each token
3. **Residual connections** around both
4. **Layer normalization** before (or after) each sub-block

### Feed-Forward Network (MLP)

This is a two-layer neural network applied to each token *independently* (no interaction between tokens). It expands to a wider dimension, applies a nonlinearity, then projects back:

```
FFN(x) = relu(x @ W1 + b1) @ W2 + b2
```

Typically the hidden dimension is 4x the embedding dimension. In GPT-3: `d_embed=12288` → `d_ff=49152`. This is where the majority of parameters live. Grant notes that attention is only about a third of the 175B total; the MLPs are the other two-thirds.

### Residual Connections

After attention: `x = x + attention(x)`
After FFN: `x = x + ffn(x)`

The residual (skip) connection lets information flow directly through the layer. Instead of replacing the embedding, each block *adds* to it. This makes training deep networks possible (96 layers would be impossible to train without residuals; gradients would vanish).

### Layer Normalization

Normalizes each token's vector to have mean 0 and standard deviation 1, then scales and shifts with learned parameters. This stabilizes training by keeping activations in a reasonable range.

```
layernorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta
```

Where `gamma` and `beta` are learned per-dimension. For this assignment, you can skip the learned parameters and just do the normalization part (gamma=1, beta=0).

### Full block structure (GPT-style, pre-norm)

```
           x (input)
           |
     +-----+-----+
     |           |
  LayerNorm     (residual)
     |           |
  Multi-Head    |
  Attention     |
     |           |
     +-----+-----+
           |
           x' = x + attention(layernorm(x))
           |
     +-----+-----+
     |           |
  LayerNorm     (residual)
     |           |
  Feed-Forward  |
  Network       |
     |           |
     +-----+-----+
           |
           x'' = x' + ffn(layernorm(x'))
           |
         (output)
```

## What to implement

### `layer_norm(x, eps=1e-6)`

Takes a 2D array `(seq_len, d_embed)`. Normalizes each row (token) independently:
1. Compute mean and variance along axis=1 (per token)
2. `(x - mean) / sqrt(var + eps)`
3. Return the normalized array

Each row should have mean ≈ 0 and std ≈ 1 after normalization.

### `feed_forward(x, W1, b1, W2, b2)`

Two-layer MLP with ReLU:
1. `hidden = relu(x @ W1 + b1)`, shape `(seq_len, d_ff)`
2. `output = hidden @ W2 + b2`, shape `(seq_len, d_embed)`

Use `np.maximum(0, x)` for ReLU (not `np.max`).

### `transformer_block(x, heads_weights, W1, b1, W2, b2, mask=True)`

The complete block:

1. **Pre-norm + attention + residual:**
   - `attn_input = layer_norm(x)`
   - `attn_out = multi_head_attention(attn_input, heads_weights, mask)`
   - `x = x + attn_out`

2. **Pre-norm + FFN + residual:**
   - `ffn_input = layer_norm(x)`
   - `ffn_out = feed_forward(ffn_input, W1, b1, W2, b2)`
   - `x = x + ffn_out`

3. Return `x`

## What to print

1. The input embeddings, after positional encoding (use assignment 07)
2. After attention sub-block, show the change
3. After layer norm, verify mean ≈ 0, std ≈ 1 per row
4. After FFN sub-block, show the change
5. The final output, this is one complete transformer block
6. Print the shapes at each stage to verify the flow

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

This is a complete transformer block, the building block of GPT-3. Stack 96 of these and you have (most of) GPT-3's architecture. Each block refines the embeddings further: attention mixes context across positions, the MLP processes each position's features, residuals preserve information, and layer norm keeps everything stable.

The ratio of parameters: attention does cross-token work with ~600M params per block, while the MLP does per-token work with ~3.3B params per block (in GPT-3). That's why Grant says attention is only a third of the model; the MLPs are the bulk.

You've built a transformer from scratch.

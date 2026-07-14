# Assignment 07: Positional Encoding

## Goal

Give the model a sense of word order by adding position information to embeddings.

## Background

The 3B1B video mentions that embeddings "also encode the position of the word" but doesn't go deep on how. Here's the problem:

**Attention is permutation-invariant.** If you shuffle the input words, the attention mechanism (Q·Kᵀ) produces the same relative scores. The model has no idea which word came first. But order matters: "the dog chased the cat" and "the cat chased the dog" mean very different things.

The solution from the original "Attention is All You Need" paper: **add a positional encoding vector to each embedding before attention**. This injects position information directly into the vectors.

### Sinusoidal encoding

For position `pos` and dimension `i` (0-indexed):

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_embed))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_embed))
```

Each dimension of the encoding is a sine or cosine wave at a different frequency. The first dimensions oscillate fast (capturing local position), the later dimensions oscillate slowly (capturing global position).

Why sine and cosine? Because `PE(pos + k)` can be expressed as a linear function of `PE(pos)` for any offset `k`. This means the model can learn to attend to relative positions, in addition to absolute ones.

### How it's used

```
input_to_attention = token_embedding + positional_encoding
```

The positional encoding has the same dimension as the embedding (`d_embed`), so they add directly.

## What to implement

### `positional_encoding(seq_len, d_embed)`

Returns a `(seq_len, d_embed)` matrix where row `pos` is the positional encoding for position `pos`.

Steps:
1. Create a `(seq_len, d_embed)` array of zeros
2. For each position `pos` and each pair of dimensions `(2i, 2i+1)`:
   - `PE[pos, 2i] = sin(pos / 10000^(2i/d_embed))`
   - `PE[pos, 2i+1] = cos(pos / 10000^(2i/d_embed))`
3. If `d_embed` is odd, the last dimension is just `sin` (no paired cosine)

Hint: Use `np.arange` for positions and dimension indices, then compute with broadcasting. Or use a loop; clarity over speed here.

### `add_positional_encoding(embeddings)`

Takes embeddings of shape `(seq_len, d_embed)`, computes positional encoding, adds it, returns the result. The positional encoding is inferred from the shape.

## What to print

1. The positional encoding matrix: you'll see wave patterns. Each row is a different position, each column is a different frequency.
2. A heatmap-style print: for a larger `seq_len` (e.g. 10) and `d_embed` (e.g. 8), print the matrix and look for the wave structure.
3. The embeddings before and after adding positional encoding: values shift slightly.
4. Show that two identical embeddings at different positions now have different vectors. This is the whole point.

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

Without positional encoding, "the cat chased the dog" and "the dog chased the cat" would produce identical attention patterns (same words, just reordered). Positional encoding breaks this symmetry by making each position's vector unique. The sinusoidal form lets the model learn relative position patterns through the attention mechanism.

Modern transformers (like LLaMA) often use **rotary positional embeddings (RoPE)** instead, which rotate the Q and K vectors rather than adding to the input. But the sinusoidal version from the original paper is the foundation to understand first.

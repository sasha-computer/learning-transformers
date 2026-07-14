# Assignment 03: Attention Scores

## Goal

Compute the attention score matrix: how much should each token attend to every other token?

## Background

The core operation of attention is a dot product. For tokens *i* and *j*, the attention score is:

```
score(i, j) = Q[i] · K[j]
```

A high score means "my query matches your key": token *i* should pay attention to token *j*.

In the 3B1B video, Grant visualizes this as a **grid of dots**, bigger dots where the dot product is larger. If the key produced by "fluffy" aligns with the query produced by "creature", that cell in the grid is a big dot. The dot for "the" vs "creature" would be small or negative. In Grant's words: *"machine learning people would say that the embeddings of fluffy and blue attend to the embedding of creature."*

When you compute this for all pairs, you get a matrix `Q @ K.T` of shape `(seq_len, seq_len)`. Row *i* is the attention pattern of token *i* across all tokens.

**Scaling:** Before softmax (next assignment), you divide by `sqrt(d_qkv)`. As Grant mentions, this is "for numerical stability": without it, large dot products would push softmax into saturated regions where gradients vanish.

**The context bottleneck:** This matrix is `(seq_len × seq_len)`, so its size grows as the **square** of the context length. This is why scaling context windows is hard, and why the attention pattern is a major computational bottleneck for LLMs.

## What to implement

### `attention_scores(Q, K)`

Takes Q and K, each shape `(seq_len, d_qkv)`. Returns the **scaled** attention score matrix of shape `(seq_len, seq_len)`.

Steps:
1. Compute `scores = Q @ K.T`, shape `(seq_len, seq_len)`
2. Scale by `1 / sqrt(d_qkv)` where `d_qkv` is the last dimension of Q
3. Return the scaled scores

## What to print

1. The raw scores `Q @ K.T` (before scaling): print the full `(seq_len, seq_len)` grid
2. The scaled scores: same grid, smaller values
3. For each row (each token), which column (which token) has the highest score? That's who this token wants to attend to.
4. Print the scaling factor `1/sqrt(d_qkv)` so you see how much it shrinks

**This matrix is the heart of the 3B1B video.** Everything else is just normalizing it and applying it.

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

The score matrix is `(seq_len, seq_len)`: every token against every token. Row *i* tells you who token *i* is "interested in." The diagonal is self-attention (a token's query dotted with its own key). This is why it's called "self-attention": the same sequence provides both queries and keys.

This is also called an **attention pattern**. The formula from the original paper: `softmax(Q·Kᵀ / √d)`. The attention pattern's size is the **square of the context size**, which is why context windows are a major bottleneck for LLMs. Recent architectures (linear attention, flash attention, etc.) aim to make this more scalable, but the basic form is what you're building here.
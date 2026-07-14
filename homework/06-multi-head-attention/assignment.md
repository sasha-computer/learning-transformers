# Assignment 06: Multi-Head Attention

## Goal

Run multiple attention heads in parallel, each with different learned weights, and combine their outputs.

## Background

From the 3B1B video: Grant explains that a single attention head might learn one type of contextual update (e.g. adjectives updating nouns). But there are many different ways context can change meaning:

- "they crashed the" preceding "car" changes what kind of car
- "wizard" near "Harry" suggests Harry Potter
- "Queen", "Sussex", "William" near "Harry" suggests Prince Harry

Each of these patterns requires different Q, K, V matrices. So we run **many attention heads in parallel**, each with its own weights, and sum their proposed changes.

GPT-3 uses **96 attention heads** per block. Each head independently computes:
- Its own attention pattern (which tokens are relevant to which)
- Its own value vectors (what to add)
- Its own proposed change (delta-e)

Then all the proposed changes are summed and added to the original embedding.

### How it works concretely

For `n_heads` heads:
1. Each head *h* has its own `W_Q^h`, `W_K^h`, `W_V^h`, `W_O^h`
2. Each head produces a `delta^h` of shape `(seq_len, d_embed)`
3. Sum all deltas: `total_delta = sum(delta^h for h in range(n_heads))`
4. Add residual: `output = embeddings + total_delta`

### Parameter counting (from the video)

Each head has 4 matrices (Q, K, V, O), each with `d_embed * d_qkv` parameters. With GPT-3's numbers:
- `d_embed = 12,288`, `d_qkv = 128`
- Each matrix: ~1.5M params
- Per head: ~6.3M params
- 96 heads: ~600M params per block

## What to implement

### `multi_head_attention(embeddings, heads_weights, mask=True)`

Takes:
- `embeddings`: shape `(seq_len, d_embed)`
- `heads_weights`: a list of tuples, one per head. Each tuple is `(W_Q, W_K, W_V, W_O)` where:
  - `W_Q`, `W_K`, `W_V`: shape `(d_embed, d_qkv)`
  - `W_O`: shape `(d_qkv, d_embed)`
- `mask`: whether to apply causal masking

Returns: `(seq_len, d_embed)`, the refined embeddings.

Steps:
1. For each head, call `single_head_attention` (from assignment 05)
2. But instead of adding the residual inside each head, collect just the deltas
3. Sum all deltas across heads
4. Add the sum to the original embeddings

**Important:** You should NOT add the residual inside each head. Each head produces a *proposed change*. The changes are summed, then the residual is added once. You'll need to either:
- Modify `single_head_attention` to optionally skip the residual, or
- Compute `head_output - embeddings` to extract just the delta from each head

### `init_heads(d_embed, d_qkv, n_heads, seed=None)`

Helper function that creates `n_heads` sets of random weight matrices. Returns the `heads_weights` list. Use `np.random.randn(...) * 0.1` for small initial values.

## What to print

1. For each head (use 3-4 heads, not 96): print the attention weight matrix. See how different heads produce different patterns.
2. The delta from each head, each one proposes a different change
3. The summed delta, all changes combined
4. The final output, original + summed delta

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

Multi-head attention is the same computation repeated with different weights. Each head can learn a different attention pattern: one might focus on the previous word, another on the subject-verb relationship, another on semantic similarity. The model's capacity to understand context comes from having many heads, each capturing different relationships.

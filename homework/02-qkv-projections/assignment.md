# Assignment 02: Q, K, V Projections

## Goal

Each token gets projected into three different roles: Query, Key, and Value.

## Background

In the 3B1B video, Grant uses a concrete example: the sentence "a fluffy blue creature roamed the verdant forest". He imagines each noun **asking a question** and each adjective **answering**:

- The noun "creature" asks: *"Hey, are there any adjectives sitting in front of me?"* That question is the **Query**.
- The adjectives "fluffy" and "blue" answer: *"Yeah, I'm an adjective and I'm in that position."* That answer is the **Key**.

Each embedding gets multiplied by a weight matrix to produce these vectors:

- **Query (Q)**: "What am I looking for?" Computed as `embedding @ W_Q`
- **Key (K)**: "What do I contain?" Computed as `embedding @ W_K`
- **Value (V)**: "What do I contribute?" Computed as `embedding @ W_V`

The query and key vectors live in a **much smaller space** than the embedding. In GPT-3: `d_embed = 12,288` but `d_qkv = 128`. The W_Q and W_K matrices are `(12,288 × 128)`, about 1.5M parameters each. The model *learns* what questions to ask and what answers to give.

The weight matrices `W_Q`, `W_K`, `W_V` are the **learned parameters**. In this assignment they're random, but in a trained model they encode meaningful projections.

## What to implement

### `stack_embeddings(embedding_dict, words)`

Takes the dict from assignment 01 and a list of words (in order), returns a 2D numpy array of shape `(seq_len, d_embed)` where row *i* is the embedding for `words[i]`.

This is a helper; you'll need stacked embeddings to do matrix operations.

### `project_qkv(embeddings, W_Q, W_K, W_V)`

Takes:
- `embeddings`: shape `(seq_len, d_embed)`
- `W_Q`, `W_K`, `W_V`: each shape `(d_embed, d_qkv)`

Returns a tuple `(Q, K, V)` where each has shape `(seq_len, d_qkv)`.

This is three matrix multiplications: `Q = embeddings @ W_Q`, etc.

## What to print

1. The input embeddings matrix, shape `(seq_len, d_embed)`
2. The three weight matrices, each `(d_embed, d_qkv)`. Use small random values: `np.random.randn(d_embed, d_qkv) * 0.1`
3. Q, K, V, each `(seq_len, d_qkv)`. Print them side by side for each token
4. Notice: the **same** input vector produces three **different** output vectors. The W matrices determine how.

## Suggested dimensions

- `d_embed = 4` (from assignment 01)
- `d_qkv = 3` (smaller so it fits on screen; in GPT-3 this is 128 vs 12,288 for the embedding)
- `seq_len = 5` (your 5 words)

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

These three matrices (`W_Q`, `W_K`, `W_V`) are the **entire learnable parameter set** of a single attention head (plus `W_O` later). Everything else (scores, softmax, weighted sum) is mechanical. The model "learns to attend" by adjusting these weights.

# Assignment 01: Embeddings

## Goal

Words become vectors. This is the input to everything that follows.

## Background

In the 3B1B video, each word is represented as a vector in a high-dimensional space. The dimensions can be thought of as "features": gender, royalty, age, etc. Similar words have similar vectors.

**The problem:** This initial embedding is a **lookup table with no reference to context**. The word "mole" gets the exact same vector whether it appears in "American shrew mole", "one mole of carbon dioxide", or "take a biopsy of the mole". The embedding only encodes the word itself. Attention (assignments 02-08) adds the surrounding context.

Your job: create a small vocabulary of word embeddings by hand, and implement cosine similarity to measure how close two vectors are.

## What to implement

Open `solution.py` and implement these two functions:

### `create_embeddings()`

Returns a `dict[str, np.ndarray]` mapping words to embedding vectors.

Requirements:
- At least 5 words
- Each embedding is a 1D numpy array of the **same length** (use `d_embed=4`)
- Pick values where you can predict relationships. For example:
  - "king" and "queen" should be similar (differ mainly in one "gender" dimension)
  - "man" and "woman" should be similar
  - "king" and "man" should share a "royalty-ish" or "power" dimension
  - "cat" and "dog" should be similar to each other but different from the royal words
- Don't overthink the exact values. The point is to build intuition.

### `cosine_similarity(a, b)`

Takes two 1D numpy arrays, returns a float in [-1, 1].

Formula: `dot(a, b) / (|a| * |b|)`

Use `np.dot` and `np.linalg.norm`. Handle the edge case where a vector is all zeros (return 0.0).

## What to print

After implementing, run your solution and print:
1. Each word and its embedding vector
2. The cosine similarity between every pair of words
3. Verify your intuitions: do "king" and "queen" have higher similarity than "king" and "cat"?

## Running

```bash
uv run solution.py        # run your code
uv run grade.py           # check your implementation
```

## Key insight

These vectors are the raw material. Attention operates on these vectors. Every operation downstream is a matrix multiply or element-wise op on them.

The 3B1B video's core example: the embedding for "tower" is some generic vector associated with large, tall nouns. If it's preceded by "Eiffel", attention should move it toward a direction encoding the Eiffel Tower (correlated with Paris, France, steel). If also preceded by "miniature", it should move away from "large, tall". But the *initial* embedding, the one you're creating in this assignment, has none of that context. It's just "tower".

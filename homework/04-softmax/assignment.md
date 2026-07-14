# Assignment 04: Softmax + Masking

## Goal

Turn raw attention scores into a normalized probability distribution. Also implement causal masking, which prevents later tokens from influencing earlier ones.

## Background

The attention score matrix from assignment 03 has values ranging from negative infinity to infinity. We need two things to happen before we can use these scores as weights:

### Softmax

Each column (or row, depending on convention) must become a probability distribution: values between 0 and 1 that sum to 1. This is what softmax does:

```
softmax(x_i) = exp(x_i) / sum_j(exp(x_j))
```

The exponential function has the nice property that it makes big scores dominate and small scores vanish. After softmax, the biggest score in a column gets the most weight.

**Numerical stability trick:** Before exponentiating, subtract the max value from each column. This prevents overflow (exp of large numbers = inf). The result is mathematically identical because softmax is shift-invariant.

### Causal Masking

In the 3B1B video, Grant explains that during training, the model predicts every next-token simultaneously. To prevent "cheating" (later tokens giving away the answer for earlier predictions), we must ensure that **later tokens never influence earlier ones**.

We do this by setting all entries *above* the diagonal in the score matrix to `-inf` **before** softmax. After softmax, `exp(-inf) = 0`, so those positions get zero weight, but the remaining values still sum to 1.

```
Before masking:          After masking + softmax:
  a  b  c  d              1.0  0    0    0
  e  f  g  h              0.3  0.7  0    0
  i  j  k  l              0.2  0.3  0.5  0
  m  n  o  p              0.1  0.2  0.3  0.4
```

Each column still sums to 1, but upper-triangular entries are forced to 0.

## What to implement

### `softmax(x, axis=1)`

Takes a 2D array, applies softmax along the specified axis.

Steps:
1. Subtract the max along the axis (for numerical stability): `x - x.max(axis=axis, keepdims=True)`
2. Exponentiate: `np.exp(...)`
3. Divide by the sum along the axis: `... / exp_vals.sum(axis=axis, keepdims=True)`

### `causal_mask(scores)`

Takes a 2D score matrix of shape `(seq_len, seq_len)`. Returns a copy where all entries **above the main diagonal** are set to `-inf` (or `-np.inf`).

Hint: `np.triu` (upper triangle) with `k=1` gives you the positions to mask.

## What to print

1. A small score matrix (e.g. 4x4) before softmax
2. After softmax: verify each column (or row, depending on your axis) sums to 1
3. The score matrix after causal masking: show the `-inf` entries
4. After softmax on the masked matrix: show the zeros in the upper triangle, verify columns still sum to 1
5. Try a "temperature" experiment: divide scores by 0.5 before softmax and see how the distribution gets sharper (more peaked). Divide by 2.0 to see it get flatter.

## Running

```bash
uv run solution.py
uv run grade.py
```

## Key insight

Softmax converts arbitrary real numbers into a probability distribution. Masking ensures the attention pattern respects causality: the future cannot affect the past. This is why GPT models are called "autoregressive": they can only look backward.

Note: the 3B1B video applies softmax **column-by-column** (each column is a probability distribution over which tokens contribute to the token at the top). In many implementations, softmax is applied **row-by-row** (each row is a probability distribution over which tokens the query attends to). These are transposes of each other. Pick one convention and be consistent. The grading script checks both.

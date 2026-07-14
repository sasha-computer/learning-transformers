# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    Compute softmax along a given axis.

    Numerically stable: subtract the max before exponentiating.

    Args:
        x: 2D array of arbitrary real numbers
        axis: which axis to apply softmax along (1 = rows, 0 = columns)

    Returns:
        Same shape as x, with values in [0, 1] summing to 1 along the axis.
    """
    # TODO: implement me
    raise NotImplementedError


def causal_mask(scores: np.ndarray) -> np.ndarray:
    """
    Apply causal masking to a score matrix.

    Sets all entries ABOVE the main diagonal to -inf.
    This prevents later tokens from attending to earlier positions.

    Args:
        scores: shape (seq_len, seq_len)

    Returns:
        Copy of scores with upper triangle (above diagonal) set to -inf.
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)

    # Small 4x4 example
    scores = np.random.randn(4, 4)
    labels = ["fluffy", "blue", "creature", "roamed"]

    print(f"=== Raw Scores (shape: {scores.shape}) ===")
    header = "         " + "  ".join(f"{w:>10s}" for w in labels)
    print(header)
    for i, w in enumerate(labels):
        row = "  ".join(f"{scores[i, j]:+10.3f}" for j in range(4))
        print(f"  {w:>10s} {row}")

    # Softmax along rows (axis=1)
    sm = softmax(scores, axis=1)
    print(f"\n=== Softmax (row-wise) ===")
    print(header)
    for i, w in enumerate(labels):
        row = "  ".join(f"{sm[i, j]:10.4f}" for j in range(4))
        print(f"  {w:>10s} {row}")
    print(f"  Row sums: {sm.sum(axis=1)}")

    # Causal mask
    masked = causal_mask(scores)
    print(f"\n=== After Causal Masking (upper triangle = -inf) ===")
    print(header)
    for i, w in enumerate(labels):
        row = "  ".join(f"{'-inf':>10s}" if np.isneginf(masked[i, j]) else f"{masked[i, j]:+10.3f}" for j in range(4))
        print(f"  {w:>10s} {row}")

    # Softmax on masked scores
    masked_sm = softmax(masked, axis=1)
    print(f"\n=== Softmax of Masked Scores ===")
    print(header)
    for i, w in enumerate(labels):
        row = "  ".join(f"{masked_sm[i, j]:10.4f}" for j in range(4))
        print(f"  {w:>10s} {row}")
    print(f"  Row sums: {masked_sm.sum(axis=1)}")
    print(f"  Upper triangle all zeros: {np.allclose(masked_sm[np.triu_indices(4, k=1)], 0.0)}")

    # Temperature experiment
    print(f"\n=== Temperature Experiment ===")
    sharp = softmax(scores / 0.5, axis=1)
    flat = softmax(scores / 2.0, axis=1)
    print(f"  Normal (temp=1.0): {sm[0]}")
    print(f"  Sharp (temp=0.5):  {sharp[0]}")
    print(f"  Flat   (temp=2.0): {flat[0]}")
    print(f"  Sharp = more peaked, Flat = more uniform")

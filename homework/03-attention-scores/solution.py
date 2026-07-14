# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def attention_scores(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Compute scaled attention scores.

    Args:
        Q: shape (seq_len, d_qkv) — queries
        K: shape (seq_len, d_qkv) — keys

    Returns:
        np.ndarray of shape (seq_len, seq_len) — scaled dot-product scores
        score(i, j) = (Q[i] · K[j]) / sqrt(d_qkv)
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)

    seq_len, d_qkv = 5, 3
    words = ["king", "queen", "man", "woman", "cat"]

    Q = np.random.randn(seq_len, d_qkv)
    K = np.random.randn(seq_len, d_qkv)

    raw_scores = Q @ K.T
    scaled = attention_scores(Q, K)
    scale_factor = 1.0 / np.sqrt(d_qkv)

    print(f"=== Raw Scores Q @ K.T (shape: {raw_scores.shape}) ===")
    print(f"  Scale factor: 1/sqrt({d_qkv}) = {scale_factor:.4f}\n")
    header = "         " + "  ".join(f"{w:>8s}" for w in words)
    print(header)
    for i, w in enumerate(words):
        row = "  ".join(f"{raw_scores[i, j]:+8.3f}" for j in range(seq_len))
        print(f"  {w:>8s} {row}")

    print(f"\n=== Scaled Scores (shape: {scaled.shape}) ===")
    print(header)
    for i, w in enumerate(words):
        row = "  ".join(f"{scaled[i, j]:+8.3f}" for j in range(seq_len))
        print(f"  {w:>8s} {row}")

    print(f"\n=== Who attends to whom? ===")
    for i, w in enumerate(words):
        best_j = np.argmax(scaled[i])
        print(f"  {w:>8s} -> attends most to {words[best_j]:>8s} (score: {scaled[i, best_j]:+.3f})")

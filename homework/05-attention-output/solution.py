# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np

# Import from previous assignments — you'll need these
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "02-qkv-projections"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "03-attention-scores"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04-softmax"))


def attention_output(attention_weights: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute the weighted sum of value vectors.

    Args:
        attention_weights: shape (seq_len, seq_len) — from softmax
        V: shape (seq_len, d_qkv) — value vectors

    Returns:
        shape (seq_len, d_qkv) — weighted values for each token
    """
    # TODO: implement me
    raise NotImplementedError


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Copy your softmax from assignment 04 here."""
    # TODO: implement me
    raise NotImplementedError


def causal_mask(scores: np.ndarray) -> np.ndarray:
    """Copy your causal_mask from assignment 04 here."""
    # TODO: implement me
    raise NotImplementedError


def single_head_attention(
    embeddings: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    W_O: np.ndarray,
    mask: bool = True,
) -> np.ndarray:
    """
    Complete single-head attention with residual connection.

    Steps:
    1. Q = embeddings @ W_Q, K = embeddings @ W_K, V = embeddings @ W_V
    2. scores = Q @ K.T / sqrt(d_qkv)
    3. If mask: apply causal_mask
    4. weights = softmax(scores, axis=1)
    5. attended = attention_output(weights, V)
    6. output = attended @ W_O
    7. return embeddings + output  (residual!)

    Args:
        embeddings: (seq_len, d_embed)
        W_Q: (d_embed, d_qkv)
        W_K: (d_embed, d_qkv)
        W_V: (d_embed, d_qkv)
        W_O: (d_qkv, d_embed)
        mask: whether to apply causal masking

    Returns:
        (seq_len, d_embed) — refined embeddings
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)

    seq_len, d_embed, d_qkv = 5, 4, 3
    words = ["fluffy", "blue", "creature", "roamed", "the"]
    embeddings = np.random.randn(seq_len, d_embed)

    W_Q = np.random.randn(d_embed, d_qkv) * 0.1
    W_K = np.random.randn(d_embed, d_qkv) * 0.1
    W_V = np.random.randn(d_embed, d_qkv) * 0.1
    W_O = np.random.randn(d_qkv, d_embed) * 0.1

    # We need softmax and causal_mask to be implemented for this to work
    try:
        refined = single_head_attention(embeddings, W_Q, W_K, W_V, W_O, mask=True)
    except NotImplementedError:
        print("Implement softmax, causal_mask, attention_output, and single_head_attention first!")
        raise

    print(f"=== Input Embeddings (shape: {embeddings.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {embeddings[i]}")

    # Show intermediate steps
    Q = embeddings @ W_Q
    K = embeddings @ W_K
    V = embeddings @ W_V
    scores = Q @ K.T / np.sqrt(d_qkv)
    masked = causal_mask(scores)
    weights = softmax(masked, axis=1)
    attended = attention_output(weights, V)
    delta = attended @ W_O

    print(f"\n=== Attention Weights (shape: {weights.shape}) ===")
    header = "         " + "  ".join(f"{w:>10s}" for w in words)
    print(header)
    for i, w in enumerate(words):
        row = "  ".join(f"{weights[i, j]:10.4f}" for j in range(seq_len))
        print(f"  {w:>10s} {row}")

    print(f"\n=== Value Vectors (shape: {V.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {V[i]}")

    print(f"\n=== Attended Values (weights @ V, shape: {attended.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {attended[i]}")

    print(f"\n=== Delta-e (attended @ W_O, shape: {delta.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {delta[i]}")

    print(f"\n=== Refined Embeddings (original + delta, shape: {refined.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {refined[i]}")

    print(f"\n=== Changes (refined - original) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {refined[i] - embeddings[i]}")

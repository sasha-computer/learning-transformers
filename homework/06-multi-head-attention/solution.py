# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Copy your softmax from assignment 04."""
    # TODO: implement me
    raise NotImplementedError


def causal_mask(scores: np.ndarray) -> np.ndarray:
    """Copy your causal_mask from assignment 04."""
    # TODO: implement me
    raise NotImplementedError


def init_heads(
    d_embed: int, d_qkv: int, n_heads: int, seed: int | None = None
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Initialize weight matrices for n_heads attention heads.

    Each head gets (W_Q, W_K, W_V, W_O) with shapes:
        W_Q, W_K, W_V: (d_embed, d_qkv)
        W_O: (d_qkv, d_embed)

    Use small random values: np.random.randn(...) * 0.1

    Returns a list of (W_Q, W_K, W_V, W_O) tuples.
    """
    # TODO: implement me
    raise NotImplementedError


def multi_head_attention(
    embeddings: np.ndarray,
    heads_weights: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    mask: bool = True,
) -> np.ndarray:
    """
    Run multiple attention heads in parallel and combine.

    Each head produces a proposed change (delta) to the embeddings.
    Sum all deltas and add to the original embeddings (residual).

    Args:
        embeddings: (seq_len, d_embed)
        heads_weights: list of (W_Q, W_K, W_V, W_O) tuples, one per head
        mask: whether to apply causal masking

    Returns:
        (seq_len, d_embed) — refined embeddings
    """
    # TODO: implement me
    # Hint: for each head:
    #   1. Q = embeddings @ W_Q, K = embeddings @ W_K, V = embeddings @ W_V
    #   2. scores = Q @ K.T / sqrt(d_qkv)
    #   3. if mask: scores = causal_mask(scores)
    #   4. weights = softmax(scores, axis=1)
    #   5. attended = weights @ V
    #   6. delta = attended @ W_O   (this is the proposed change, NOT the residual)
    # Then: output = embeddings + sum(all deltas)
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)

    seq_len, d_embed, d_qkv, n_heads = 5, 4, 3, 3
    words = ["fluffy", "blue", "creature", "roamed", "the"]
    embeddings = np.random.randn(seq_len, d_embed)

    heads_weights = init_heads(d_embed, d_qkv, n_heads, seed=42)

    print(f"=== Multi-Head Attention: {n_heads} heads ===")
    print(f"  seq_len={seq_len}, d_embed={d_embed}, d_qkv={d_qkv}\n")

    # Show each head's attention pattern
    for h, (W_Q, W_K, W_V, W_O) in enumerate(heads_weights):
        Q = embeddings @ W_Q
        K = embeddings @ W_K
        scores = Q @ K.T / np.sqrt(d_qkv)
        if True:
            scores = causal_mask(scores)
        weights = softmax(scores, axis=1)

        print(f"  Head {h} attention pattern:")
        header = "           " + "  ".join(f"{w:>10s}" for w in words)
        print(header)
        for i, w in enumerate(words):
            row = "  ".join(f"{weights[i, j]:10.4f}" for j in range(seq_len))
            print(f"    {w:>10s} {row}")
        print()

    result = multi_head_attention(embeddings, heads_weights, mask=True)

    print(f"=== Original Embeddings ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {embeddings[i]}")

    print(f"\n=== Refined Embeddings (after {n_heads} heads) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {result[i]}")

    print(f"\n=== Total Change (refined - original) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {result[i] - embeddings[i]}")

    print(f"\n=== Each head's individual contribution ===")
    for h, (W_Q, W_K, W_V, W_O) in enumerate(heads_weights):
        Q = embeddings @ W_Q
        K = embeddings @ W_K
        V = embeddings @ W_V
        scores = Q @ K.T / np.sqrt(d_qkv)
        scores = causal_mask(scores)
        weights = softmax(scores, axis=1)
        delta = (weights @ V) @ W_O
        print(f"  Head {h} delta for 'creature': {delta[2]}")

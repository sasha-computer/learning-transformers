# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def stack_embeddings(embedding_dict: dict[str, np.ndarray], words: list[str]) -> np.ndarray:
    """
    Stack embeddings into a 2D matrix.

    Args:
        embedding_dict: dict mapping word -> 1D embedding array
        words: list of words in the desired order

    Returns:
        np.ndarray of shape (seq_len, d_embed) where row i is embeddings[words[i]]
    """
    stacked_array = np.zeros((len(words), len(embedding_dict[words[0]])))
    for word in words:
        stacked_array[words.index(word)] = embedding_dict[word]
    return stacked_array


def project_qkv(
    embeddings: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project embeddings into Query, Key, Value spaces.

    Args:
        embeddings: shape (seq_len, d_embed)
        W_Q: shape (d_embed, d_qkv)
        W_K: shape (d_embed, d_qkv)
        W_V: shape (d_embed, d_qkv)

    Returns:
        (Q, K, V) each of shape (seq_len, d_qkv)
    """
    Q = np.dot(embeddings, W_Q)
    K = np.dot(embeddings, W_K)
    V = np.dot(embeddings, W_V)
    return Q, K, V


if __name__ == "__main__":
    np.random.seed(42)

    # Mini vocabulary with d_embed=4
    embedding_dict = {
        "king":  np.array([0.9, 0.8, 0.1, 0.0]),
        "queen": np.array([0.9, 0.8, 0.0, 0.7]),
        "man":   np.array([0.6, 0.5, 0.1, 0.0]),
        "woman": np.array([0.6, 0.5, 0.0, 0.7]),
        "cat":   np.array([0.1, 0.2, 0.9, 0.3]),
    }
    words = list(embedding_dict.keys())

    d_embed = 4
    d_qkv = 3

    embeddings = stack_embeddings(embedding_dict, words)
    print(f"=== Embeddings (shape: {embeddings.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>8s}: {embeddings[i]}")

    W_Q = np.random.randn(d_embed, d_qkv) * 0.1
    W_K = np.random.randn(d_embed, d_qkv) * 0.1
    W_V = np.random.randn(d_embed, d_qkv) * 0.1

    print(f"\n=== Weight Matrices (each {d_embed}x{d_qkv}) ===")
    print(f"  W_Q:\n{W_Q}")
    print(f"  W_K:\n{W_K}")
    print(f"  W_V:\n{W_V}")

    Q, K, V = project_qkv(embeddings, W_Q, W_K, W_V)

    print(f"\n=== Projections (each shape: {Q.shape}) ===")
    for i, w in enumerate(words):
        print(f"  {w:>8s}:")
        print(f"    Q = {Q[i]}")
        print(f"    K = {K[i]}")
        print(f"    V = {V[i]}")

    print("\n=== Observation ===")
    print("Same input -> three different vectors. The W matrices define the roles.")

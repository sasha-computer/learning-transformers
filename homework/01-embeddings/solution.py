# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def create_embeddings() -> dict[str, np.ndarray]:
    """
    Create a small vocabulary of word embeddings.

    Returns a dict mapping word strings to 1D numpy arrays.
    All arrays must have the same length (use d_embed=4).
    Include at least 5 words.

    Pick values where you can predict relationships:
    - "king" and "queen" should be similar
    - "man" and "woman" should be similar
    - "cat" and "dog" should be similar to each other but different from the rest
    """
    # TODO: implement me
    raise NotImplementedError


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Formula: dot(a, b) / (|a| * |b|)
    Returns a float in [-1, 1].
    If either vector has zero norm, return 0.0.
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    embeddings = create_embeddings()
    print("=== Word Embeddings ===")
    for word, vec in embeddings.items():
        print(f"  {word:>8s}: {vec}")

    print("\n=== Cosine Similarities ===")
    words = list(embeddings.keys())
    for i, w1 in enumerate(words):
        for w2 in words[i + 1:]:
            sim = cosine_similarity(embeddings[w1], embeddings[w2])
            print(f"  {w1:>8s} ~ {w2:<8s}: {sim:+.4f}")

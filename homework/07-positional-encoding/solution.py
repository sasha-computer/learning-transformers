# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


def positional_encoding(seq_len: int, d_embed: int) -> np.ndarray:
    """
    Compute sinusoidal positional encoding.

    For position pos and dimension i:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_embed))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_embed))

    Args:
        seq_len: number of positions
        d_embed: embedding dimension

    Returns:
        (seq_len, d_embed) array of positional encodings
    """
    # TODO: implement me
    raise NotImplementedError


def add_positional_encoding(embeddings: np.ndarray) -> np.ndarray:
    """
    Add positional encoding to a batch of embeddings.

    Args:
        embeddings: (seq_len, d_embed)

    Returns:
        (seq_len, d_embed) — embeddings + positional encoding
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    seq_len, d_embed = 8, 8

    pe = positional_encoding(seq_len, d_embed)

    print(f"=== Positional Encoding (shape: {pe.shape}) ===")
    print(f"{'pos':>4s}", end="")
    for i in range(d_embed):
        print(f"  {'dim'+str(i):>8s}", end="")
    print()

    for pos in range(seq_len):
        print(f"{pos:4d}", end="")
        for i in range(d_embed):
            print(f"  {pe[pos, i]:+8.4f}", end="")
        print()

    # Visualize with text-based heatmap
    print(f"\n=== Heatmap (approximate) ===")
    for pos in range(seq_len):
        row = ""
        for i in range(d_embed):
            val = pe[pos, i]
            if val > 0.7:
                row += "  ██"
            elif val > 0.3:
                row += "  ▓▓"
            elif val > -0.3:
                row += "  ··"
            elif val > -0.7:
                row += "  ▒▒"
            else:
                row += "  ░░"
        print(f"  pos {pos}: {row}")

    # Show that identical embeddings at different positions become different
    print(f"\n=== Position Effect ===")
    same_word = np.ones((3, d_embed)) * 0.5  # 3 copies of the same embedding
    with_pos = add_positional_encoding(same_word)

    words = ["word@0", "word@1", "word@2"]
    for i, w in enumerate(words):
        print(f"  {w}: {with_pos[i]}")
    print(f"  All three are different: {not (np.allclose(with_pos[0], with_pos[1]) or np.allclose(with_pos[1], with_pos[2]))}")

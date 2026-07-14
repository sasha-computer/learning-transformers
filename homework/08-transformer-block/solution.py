# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import numpy as np


# --- Copy your implementations from previous assignments ---

def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """From assignment 04."""
    # TODO: implement me
    raise NotImplementedError


def causal_mask(scores: np.ndarray) -> np.ndarray:
    """From assignment 04."""
    # TODO: implement me
    raise NotImplementedError


def init_heads(d_embed, d_qkv, n_heads, seed=None):
    """From assignment 06."""
    # TODO: implement me
    raise NotImplementedError


def multi_head_attention(embeddings, heads_weights, mask=True):
    """From assignment 06."""
    # TODO: implement me
    raise NotImplementedError


def positional_encoding(seq_len, d_embed):
    """From assignment 07."""
    # TODO: implement me
    raise NotImplementedError


# --- New implementations for this assignment ---

def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Apply layer normalization to each row (token) independently.

    For each row:
        normalized = (x - mean) / sqrt(var + eps)

    Args:
        x: shape (seq_len, d_embed)
        eps: small constant for numerical stability

    Returns:
        Same shape, each row has mean ~0 and std ~1
    """
    # TODO: implement me
    raise NotImplementedError


def feed_forward(
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """
    Two-layer feed-forward network with ReLU.

    Steps:
        hidden = relu(x @ W1 + b1)    -> (seq_len, d_ff)
        output = hidden @ W2 + b2      -> (seq_len, d_embed)

    Args:
        x: (seq_len, d_embed)
        W1: (d_embed, d_ff)
        b1: (d_ff,)
        W2: (d_ff, d_embed)
        b2: (d_embed,)

    Returns:
        (seq_len, d_embed)
    """
    # TODO: implement me
    raise NotImplementedError


def transformer_block(
    x: np.ndarray,
    heads_weights: list,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    mask: bool = True,
) -> np.ndarray:
    """
    Complete transformer block (pre-norm style):

    1. x = x + multi_head_attention(layer_norm(x), heads_weights, mask)
    2. x = x + feed_forward(layer_norm(x), W1, b1, W2, b2)
    3. return x

    Args:
        x: (seq_len, d_embed) — input embeddings (with positional encoding)
        heads_weights: list of (W_Q, W_K, W_V, W_O) for multi-head attention
        W1: (d_embed, d_ff) — FFN first layer weights
        b1: (d_ff,) — FFN first layer bias
        W2: (d_ff, d_embed) — FFN second layer weights
        b2: (d_embed,) — FFN second layer bias
        mask: whether to apply causal masking in attention

    Returns:
        (seq_len, d_embed) — refined embeddings
    """
    # TODO: implement me
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)

    seq_len, d_embed, d_qkv, n_heads, d_ff = 5, 4, 3, 3, 8
    words = ["fluffy", "blue", "creature", "roamed", "the"]

    # Create embeddings + positional encoding
    embeddings = np.random.randn(seq_len, d_embed)
    pe = positional_encoding(seq_len, d_embed)
    x = embeddings + pe

    print(f"=== Input (embeddings + positional encoding) ===")
    print(f"  shape: {x.shape}")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {x[i]}")

    # Initialize weights
    heads_weights = init_heads(d_embed, d_qkv, n_heads, seed=42)
    W1 = np.random.randn(d_embed, d_ff) * 0.1
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_embed) * 0.1
    b2 = np.zeros(d_embed)

    # Run the block
    try:
        output = transformer_block(x, heads_weights, W1, b1, W2, b2, mask=True)
    except NotImplementedError:
        print("\nImplement all functions first!")
        raise

    # Show intermediate steps
    print(f"\n=== After Layer Norm (pre-attention) ===")
    normed = layer_norm(x)
    for i, w in enumerate(words):
        print(f"  {w:>10s}: mean={normed[i].mean():+.4f}, std={normed[i].std():.4f}")

    print(f"\n=== After Attention Sub-block ===")
    attn_out = multi_head_attention(layer_norm(x), heads_weights, mask=True)
    after_attn = x + attn_out
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {after_attn[i]}")

    print(f"\n=== After Layer Norm (pre-FFN) ===")
    normed2 = layer_norm(after_attn)
    for i, w in enumerate(words):
        print(f"  {w:>10s}: mean={normed2[i].mean():+.4f}, std={normed2[i].std():.4f}")

    print(f"\n=== After FFN Sub-block ===")
    ffn_out = feed_forward(layer_norm(after_attn), W1, b1, W2, b2)
    after_ffn = after_attn + ffn_out
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {after_ffn[i]}")

    print(f"\n=== Final Output ===")
    print(f"  shape: {output.shape}")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {output[i]}")

    print(f"\n=== Total Change (output - input) ===")
    for i, w in enumerate(words):
        print(f"  {w:>10s}: {output[i] - x[i]}")

    print(f"\n=== Shape Flow ===")
    print(f"  input:              {x.shape}")
    print(f"  after layer_norm:   {layer_norm(x).shape}")
    print(f"  after attention:    {after_attn.shape}")
    print(f"  after layer_norm:   {layer_norm(after_attn).shape}")
    print(f"  after FFN:          {after_ffn.shape}")
    print(f"  output:             {output.shape}")

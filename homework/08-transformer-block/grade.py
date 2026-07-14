# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 08: Complete Transformer Block."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import solution

passed = 0
failed = 0
total = 0


def check(name: str, condition: bool, detail: str = ""):
    global passed, failed, total
    total += 1
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name} {detail}")


print("=" * 50)
print("Assignment 08: Complete Transformer Block")
print("=" * 50)

# --- Test layer_norm ---
print("\n[Test] layer_norm()")
try:
    x = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
        [-1.0, 0.0, 1.0, 2.0],
    ])
    normed = solution.layer_norm(x)

    check("returns np.ndarray", isinstance(normed, np.ndarray))
    check("shape preserved", normed.shape == x.shape)

    row_means = normed.mean(axis=1)
    check("each row mean ~0", np.allclose(row_means, 0.0, atol=1e-5),
          f"(got {row_means})")

    row_stds = normed.std(axis=1)
    check("each row std ~1", np.allclose(row_stds, 1.0, atol=1e-5),
          f"(got {row_stds})")

    # Different scale inputs should produce same normalized output
    x1 = np.array([[1.0, 2.0, 3.0, 4.0]])
    x2 = np.array([[10.0, 20.0, 30.0, 40.0]])
    n1 = solution.layer_norm(x1)
    n2 = solution.layer_norm(x2)
    check("scale-invariant", np.allclose(n1, n2, atol=1e-5))
except NotImplementedError:
    check("layer_norm implemented", False, "(NotImplementedError)")
except Exception as e:
    check("layer_norm runs", False, f"({e})")

# --- Test feed_forward ---
print("\n[Test] feed_forward()")
try:
    np.random.seed(42)
    seq_len, d_embed, d_ff = 4, 4, 8
    x = np.random.randn(seq_len, d_embed)
    W1 = np.random.randn(d_embed, d_ff) * 0.1
    b1 = np.random.randn(d_ff) * 0.1
    W2 = np.random.randn(d_ff, d_embed) * 0.1
    b2 = np.random.randn(d_embed) * 0.1

    out = solution.feed_forward(x, W1, b1, W2, b2)

    check("returns np.ndarray", isinstance(out, np.ndarray))
    check("output shape is (4, 4)", out.shape == (seq_len, d_embed),
          f"(got {out.shape})")

    # Verify manual computation
    hidden = np.maximum(0, x @ W1 + b1)
    expected = hidden @ W2 + b2
    check("matches manual FFN computation", np.allclose(out, expected))

    # With all-negative input after W1+b1, ReLU should zero it out
    x_neg = np.ones((1, d_embed)) * -100
    out_neg = solution.feed_forward(x_neg, W1, b1, W2, b2)
    # hidden would be all zeros if relu kills everything (unlikely with small weights)
    # Just check it runs and produces right shape
    check("FFN handles extreme input", out_neg.shape == (1, d_embed))
except NotImplementedError:
    check("feed_forward implemented", False, "(NotImplementedError)")
except Exception as e:
    check("feed_forward runs", False, f"({e})")

# --- Test previous assignment functions ---
print("\n[Test] prerequisite functions (softmax, mask, init_heads, multi_head_attention, positional_encoding)")
try:
    sm = solution.softmax(np.array([[1.0, 2.0, 3.0]]), axis=1)
    check("softmax works", np.allclose(sm.sum(axis=1), 1.0))

    masked = solution.causal_mask(np.array([[1.0, 2.0], [3.0, 4.0]]))
    check("causal_mask works", np.isneginf(masked[0, 1]))

    pe = solution.positional_encoding(3, 4)
    check("positional_encoding works", pe.shape == (3, 4))

    heads = solution.init_heads(4, 3, 2, seed=42)
    check("init_heads works", len(heads) == 2)

    emb = np.random.randn(3, 4)
    mha_out = solution.multi_head_attention(emb, heads, mask=True)
    check("multi_head_attention works", mha_out.shape == (3, 4))
except NotImplementedError:
    check("prerequisites implemented", False, "(NotImplementedError)")
except Exception as e:
    check("prerequisites run", False, f"({e})")

# --- Test transformer_block ---
print("\n[Test] transformer_block()")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv, n_heads, d_ff = 5, 4, 3, 3, 8
    x = np.random.randn(seq_len, d_embed)

    heads_weights = solution.init_heads(d_embed, d_qkv, n_heads, seed=42)
    W1 = np.random.randn(d_embed, d_ff) * 0.1
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_embed) * 0.1
    b2 = np.zeros(d_embed)

    out = solution.transformer_block(x, heads_weights, W1, b1, W2, b2, mask=True)

    check("returns np.ndarray", isinstance(out, np.ndarray))
    check("output shape is (5, 4)", out.shape == (seq_len, d_embed),
          f"(got {out.shape})")

    # Should differ from input
    check("output differs from input", not np.allclose(out, x))

    # Verify manual computation
    attn_input = solution.layer_norm(x)
    attn_out = solution.multi_head_attention(attn_input, heads_weights, mask=True)
    after_attn = x + attn_out

    ffn_input = solution.layer_norm(after_attn)
    ffn_out = solution.feed_forward(ffn_input, W1, b1, W2, b2)
    expected = after_attn + ffn_out

    check("matches manual block computation", np.allclose(out, expected),
          f"(max diff: {np.max(np.abs(out - expected)):.6f})")
except NotImplementedError:
    check("transformer_block implemented", False, "(NotImplementedError)")
except Exception as e:
    check("transformer_block runs", False, f"({e})")

# --- Test stacking two blocks ---
print("\n[Test] stacking two blocks")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv, n_heads, d_ff = 5, 4, 3, 3, 8
    x = np.random.randn(seq_len, d_embed)

    heads1 = solution.init_heads(d_embed, d_qkv, n_heads, seed=42)
    W1_a = np.random.randn(d_embed, d_ff) * 0.1
    b1_a = np.zeros(d_ff)
    W2_a = np.random.randn(d_ff, d_embed) * 0.1
    b2_a = np.zeros(d_embed)

    heads2 = solution.init_heads(d_embed, d_qkv, n_heads, seed=99)
    W1_b = np.random.randn(d_embed, d_ff) * 0.1
    b1_b = np.zeros(d_ff)
    W2_b = np.random.randn(d_ff, d_embed) * 0.1
    b2_b = np.zeros(d_embed)

    out1 = solution.transformer_block(x, heads1, W1_a, b1_a, W2_a, b2_a, mask=True)
    out2 = solution.transformer_block(out1, heads2, W1_b, b1_b, W2_b, b2_b, mask=True)

    check("two blocks produce valid output", out2.shape == (seq_len, d_embed))
    check("second block changes the output", not np.allclose(out2, out1))
    check("two blocks differ from one", not np.allclose(out2, out1))
except Exception as e:
    check("stacking test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

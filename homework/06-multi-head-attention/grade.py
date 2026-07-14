# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 06: Multi-Head Attention."""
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
print("Assignment 06: Multi-Head Attention")
print("=" * 50)

# --- Test init_heads ---
print("\n[Test] init_heads()")
try:
    heads = solution.init_heads(d_embed=4, d_qkv=3, n_heads=3, seed=42)

    check("returns a list", isinstance(heads, list))
    check("has 3 heads", len(heads) == 3)

    for h, (W_Q, W_K, W_V, W_O) in enumerate(heads):
        check(f"head {h} W_Q shape (4, 3)", W_Q.shape == (4, 3), f"(got {W_Q.shape})")
        check(f"head {h} W_K shape (4, 3)", W_K.shape == (4, 3), f"(got {W_K.shape})")
        check(f"head {h} W_V shape (4, 3)", W_V.shape == (4, 3), f"(got {W_V.shape})")
        check(f"head {h} W_O shape (3, 4)", W_O.shape == (3, 4), f"(got {W_O.shape})")

    # Verify heads are different
    check("heads have different W_Q", not np.allclose(heads[0][0], heads[1][0]))
except NotImplementedError:
    check("init_heads implemented", False, "(NotImplementedError)")
except Exception as e:
    check("init_heads runs", False, f"({e})")

# --- Test softmax and causal_mask ---
print("\n[Test] softmax + causal_mask (re-implemented)")
try:
    x = np.array([[1.0, 2.0, 3.0]])
    sm = solution.softmax(x, axis=1)
    check("softmax works", np.allclose(sm.sum(axis=1), 1.0))

    scores = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    masked = solution.causal_mask(scores)
    check("causal_mask works", np.all(np.isneginf(masked[np.triu_indices(3, k=1)])))
except NotImplementedError:
    check("softmax/causal_mask implemented", False, "(NotImplementedError)")
except Exception as e:
    check("softmax/causal_mask runs", False, f"({e})")

# --- Test multi_head_attention ---
print("\n[Test] multi_head_attention()")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv, n_heads = 5, 4, 3, 3
    embeddings = np.random.randn(seq_len, d_embed)
    heads_weights = solution.init_heads(d_embed, d_qkv, n_heads, seed=42)

    result = solution.multi_head_attention(embeddings, heads_weights, mask=True)

    check("returns np.ndarray", isinstance(result, np.ndarray))
    check("output shape is (5, 4)", result.shape == (seq_len, d_embed),
          f"(got {result.shape})")

    # Should differ from original
    check("output differs from input", not np.allclose(result, embeddings))

    # Verify it equals embeddings + sum of deltas
    total_delta = np.zeros_like(embeddings)
    d_qkv_actual = heads_weights[0][0].shape[1]
    for W_Q, W_K, W_V, W_O in heads_weights:
        Q = embeddings @ W_Q
        K = embeddings @ W_K
        V = embeddings @ W_V
        scores = Q @ K.T / np.sqrt(d_qkv_actual)
        scores = solution.causal_mask(scores)
        weights = solution.softmax(scores, axis=1)
        delta = (weights @ V) @ W_O
        total_delta += delta

    expected = embeddings + total_delta
    check("matches manual computation", np.allclose(result, expected),
          f"(max diff: {np.max(np.abs(result - expected)):.6f})")
except NotImplementedError:
    check("multi_head_attention implemented", False, "(NotImplementedError)")
except Exception as e:
    check("multi_head_attention runs", False, f"({e})")

# --- Test with 1 head (should match single head) ---
print("\n[Test] single head consistency")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv = 5, 4, 3
    embeddings = np.random.randn(seq_len, d_embed)
    single_head = solution.init_heads(d_embed, d_qkv, 1, seed=42)

    result = solution.multi_head_attention(embeddings, single_head, mask=True)

    W_Q, W_K, W_V, W_O = single_head[0]
    Q = embeddings @ W_Q
    K = embeddings @ W_K
    V = embeddings @ W_V
    scores = Q @ K.T / np.sqrt(d_qkv)
    scores = solution.causal_mask(scores)
    weights = solution.softmax(scores, axis=1)
    expected = embeddings + (weights @ V) @ W_O

    check("1 head matches manual single-head", np.allclose(result, expected))
except Exception as e:
    check("single head test runs", False, f"({e})")

# --- Test that more heads produce different output ---
print("\n[Test] different head counts")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv = 5, 4, 3
    embeddings = np.random.randn(seq_len, d_embed)

    h1 = solution.init_heads(d_embed, d_qkv, 1, seed=42)
    h3 = solution.init_heads(d_embed, d_qkv, 3, seed=42)

    r1 = solution.multi_head_attention(embeddings, h1, mask=True)
    r3 = solution.multi_head_attention(embeddings, h3, mask=True)

    check("3 heads != 1 head", not np.allclose(r1, r3))
except Exception as e:
    check("head count test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

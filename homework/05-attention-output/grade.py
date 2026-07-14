# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 05: Attention Output."""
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
print("Assignment 05: Attention Output")
print("=" * 50)

# --- Test attention_output ---
print("\n[Test] attention_output()")
try:
    weights = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.3, 0.3, 0.4],
    ])
    V = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    out = solution.attention_output(weights, V)

    check("returns np.ndarray", isinstance(out, np.ndarray))
    check("shape is (3, 2)", out.shape == (3, 2), f"(got {out.shape})")

    # Row 0: 1.0 * V[0] + 0 * V[1] + 0 * V[2] = [1, 0]
    check("row 0 = 1.0*V[0]", np.allclose(out[0], [1.0, 0.0]), f"(got {out[0]})")

    # Row 1: 0.5 * V[0] + 0.5 * V[1] + 0 * V[2] = [0.5, 0.5]
    check("row 1 = 0.5*V[0] + 0.5*V[1]", np.allclose(out[1], [0.5, 0.5]), f"(got {out[1]})")

    # Row 2: 0.3*V[0] + 0.3*V[1] + 0.4*V[2] = [0.7, 0.7]
    expected_row2 = 0.3 * V[0] + 0.3 * V[1] + 0.4 * V[2]
    check("row 2 = weighted sum", np.allclose(out[2], expected_row2), f"(got {out[2]}, expected {expected_row2})")
except NotImplementedError:
    check("attention_output implemented", False, "(NotImplementedError)")
except Exception as e:
    check("attention_output runs", False, f"({e})")

# --- Test softmax ---
print("\n[Test] softmax (re-implemented)")
try:
    x = np.array([[1.0, 2.0, 3.0]])
    sm = solution.softmax(x, axis=1)
    check("softmax rows sum to 1", np.allclose(sm.sum(axis=1), 1.0))
    check("softmax is correct", np.allclose(sm, np.exp(x - x.max()) / np.exp(x - x.max()).sum()))
except NotImplementedError:
    check("softmax implemented", False, "(NotImplementedError)")
except Exception as e:
    check("softmax runs", False, f"({e})")

# --- Test causal_mask ---
print("\n[Test] causal_mask (re-implemented)")
try:
    scores = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ])
    masked = solution.causal_mask(scores)
    check("upper triangle is -inf", np.all(np.isneginf(masked[np.triu_indices(3, k=1)])))
    check("diagonal preserved", np.allclose(np.diag(masked), [1, 5, 9]))
except NotImplementedError:
    check("causal_mask implemented", False, "(NotImplementedError)")
except Exception as e:
    check("causal_mask runs", False, f"({e})")

# --- Test single_head_attention ---
print("\n[Test] single_head_attention()")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv = 5, 4, 3
    embeddings = np.random.randn(seq_len, d_embed)
    W_Q = np.random.randn(d_embed, d_qkv) * 0.1
    W_K = np.random.randn(d_embed, d_qkv) * 0.1
    W_V = np.random.randn(d_embed, d_qkv) * 0.1
    W_O = np.random.randn(d_qkv, d_embed) * 0.1

    result = solution.single_head_attention(embeddings, W_Q, W_K, W_V, W_O, mask=True)

    check("returns np.ndarray", isinstance(result, np.ndarray))
    check("output shape is (5, 4)", result.shape == (seq_len, d_embed),
          f"(got {result.shape})")

    # Should be different from original (attention changed it)
    check("output differs from input", not np.allclose(result, embeddings))

    # But should be close (small weights * 0.1)
    diff = np.abs(result - embeddings)
    check("changes are small (weights * 0.1)", np.max(diff) < 1.0,
          f"(max diff: {np.max(diff):.4f})")

    # Verify residual: result = embeddings + (attended @ W_O)
    # First row should only attend to itself (masked)
    Q = embeddings @ W_Q
    K = embeddings @ W_K
    V = embeddings @ W_V
    scores = Q @ K.T / np.sqrt(d_qkv)
    masked = solution.causal_mask(scores)
    weights = solution.softmax(masked, axis=1)
    attended = solution.attention_output(weights, V)
    expected = embeddings + attended @ W_O
    check("matches manual computation", np.allclose(result, expected))
except NotImplementedError:
    check("single_head_attention implemented", False, "(NotImplementedError)")
except Exception as e:
    check("single_head_attention runs", False, f"({e})")

# --- Test without masking ---
print("\n[Test] single_head_attention (no mask)")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv = 5, 4, 3
    embeddings = np.random.randn(seq_len, d_embed)
    W_Q = np.random.randn(d_embed, d_qkv) * 0.1
    W_K = np.random.randn(d_embed, d_qkv) * 0.1
    W_V = np.random.randn(d_embed, d_qkv) * 0.1
    W_O = np.random.randn(d_qkv, d_embed) * 0.1

    result_masked = solution.single_head_attention(embeddings, W_Q, W_K, W_V, W_O, mask=True)
    result_unmasked = solution.single_head_attention(embeddings, W_Q, W_K, W_V, W_O, mask=False)

    check("masked != unmasked", not np.allclose(result_masked, result_unmasked))
except Exception as e:
    check("no-mask test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

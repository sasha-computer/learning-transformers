# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 02: Q, K, V Projections."""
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
print("Assignment 02: Q, K, V Projections")
print("=" * 50)

# --- Test stack_embeddings ---
print("\n[Test] stack_embeddings()")
try:
    emb_dict = {
        "a": np.array([1.0, 2.0]),
        "b": np.array([3.0, 4.0]),
        "c": np.array([5.0, 6.0]),
    }
    words = ["a", "b", "c"]
    stacked = solution.stack_embeddings(emb_dict, words)

    check("returns np.ndarray", isinstance(stacked, np.ndarray))
    check("shape is (3, 2)", stacked.shape == (3, 2), f"(got {stacked.shape})")
    check("row 0 matches word 'a'", np.allclose(stacked[0], [1.0, 2.0]))
    check("row 1 matches word 'b'", np.allclose(stacked[1], [3.0, 4.0]))
    check("row 2 matches word 'c'", np.allclose(stacked[2], [5.0, 6.0]))

    # Test ordering matters
    reordered = solution.stack_embeddings(emb_dict, ["c", "a", "b"])
    check("reordering works", np.allclose(reordered[0], [5.0, 6.0]))
except NotImplementedError:
    check("stack_embeddings implemented", False, "(NotImplementedError)")
except Exception as e:
    check("stack_embeddings runs", False, f"({e})")

# --- Test project_qkv ---
print("\n[Test] project_qkv()")
try:
    np.random.seed(42)
    seq_len, d_embed, d_qkv = 5, 4, 3
    embeddings = np.random.randn(seq_len, d_embed)
    W_Q = np.random.randn(d_embed, d_qkv) * 0.1
    W_K = np.random.randn(d_embed, d_qkv) * 0.1
    W_V = np.random.randn(d_embed, d_qkv) * 0.1

    Q, K, V = solution.project_qkv(embeddings, W_Q, W_K, W_V)

    check("Q shape is (5, 3)", Q.shape == (seq_len, d_qkv), f"(got {Q.shape})")
    check("K shape is (5, 3)", K.shape == (seq_len, d_qkv), f"(got {K.shape})")
    check("V shape is (5, 3)", V.shape == (seq_len, d_qkv), f"(got {V.shape})")

    # Verify correctness: Q should be embeddings @ W_Q
    expected_Q = embeddings @ W_Q
    check("Q = embeddings @ W_Q", np.allclose(Q, expected_Q))

    expected_K = embeddings @ W_K
    check("K = embeddings @ W_K", np.allclose(K, expected_K))

    expected_V = embeddings @ W_V
    check("V = embeddings @ W_V", np.allclose(V, expected_V))

    # Verify Q, K, V are actually different
    check("Q != K (different projections)", not np.allclose(Q, K))
    check("Q != V (different projections)", not np.allclose(Q, V))
    check("K != V (different projections)", not np.allclose(K, V))
except NotImplementedError:
    check("project_qkv implemented", False, "(NotImplementedError)")
except Exception as e:
    check("project_qkv runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

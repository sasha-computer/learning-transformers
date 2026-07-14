# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 03: Attention Scores."""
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
print("Assignment 03: Attention Scores")
print("=" * 50)

# --- Test attention_scores ---
print("\n[Test] attention_scores()")
try:
    np.random.seed(42)
    seq_len, d_qkv = 5, 3
    Q = np.random.randn(seq_len, d_qkv)
    K = np.random.randn(seq_len, d_qkv)

    scores = solution.attention_scores(Q, K)

    check("returns np.ndarray", isinstance(scores, np.ndarray))
    check("shape is (5, 5)", scores.shape == (seq_len, seq_len), f"(got {scores.shape})")

    # Check scaling
    raw = Q @ K.T
    expected = raw / np.sqrt(d_qkv)
    check("scores are scaled by 1/sqrt(d_qkv)", np.allclose(scores, expected),
          f"(expected max diff ~0, got {np.max(np.abs(scores - expected)):.6f})")

    # Check the values match the dot product formula
    manual = np.zeros((seq_len, seq_len))
    for i in range(seq_len):
        for j in range(seq_len):
            manual[i, j] = np.dot(Q[i], K[j]) / np.sqrt(d_qkv)
    check("matches manual dot product computation", np.allclose(scores, manual))

    # Different d_qkv should use different scale
    Q2 = np.random.randn(3, 8)
    K2 = np.random.randn(3, 8)
    scores2 = solution.attention_scores(Q2, K2)
    expected2 = (Q2 @ K2.T) / np.sqrt(8)
    check("scaling adapts to d_qkv=8", np.allclose(scores2, expected2))
except NotImplementedError:
    check("attention_scores implemented", False, "(NotImplementedError)")
except Exception as e:
    check("attention_scores runs", False, f"({e})")

# --- Test with known values ---
print("\n[Test] known value verification")
try:
    Q = np.array([[1.0, 0.0, 0.0]])
    K = np.array([[1.0, 0.0, 0.0]])
    score = solution.attention_scores(Q, K)
    expected = 1.0 / np.sqrt(3)
    check("identical Q,K -> 1/sqrt(3)", np.allclose(score, expected),
          f"(got {score}, expected {expected})")

    Q = np.array([[1.0, 0.0, 0.0]])
    K = np.array([[0.0, 1.0, 0.0]])
    score = solution.attention_scores(Q, K)
    check("orthogonal Q,K -> 0.0", np.allclose(score, 0.0),
          f"(got {score})")
except Exception as e:
    check("known value test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

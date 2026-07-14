# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 04: Softmax + Masking."""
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
print("Assignment 04: Softmax + Masking")
print("=" * 50)

# --- Test softmax ---
print("\n[Test] softmax()")
try:
    # Row-wise softmax (axis=1)
    x = np.array([
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0],
        [10.0, -10.0, 0.0],
    ])
    sm = solution.softmax(x, axis=1)

    check("returns np.ndarray", isinstance(sm, np.ndarray))
    check("shape preserved", sm.shape == x.shape)

    row_sums = sm.sum(axis=1)
    check("rows sum to 1", np.allclose(row_sums, 1.0), f"(got {row_sums})")

    check("values in [0, 1]", np.all(sm >= 0) and np.all(sm <= 1))

    # Uniform row -> uniform softmax
    check("uniform input -> uniform output", np.allclose(sm[1], 1/3),
          f"(got {sm[1]})")

    # Row with dominant value should be peaked
    check("dominant value gets most weight", np.argmax(sm[0]) == 2,
          f"(got {sm[0]})")

    # Column-wise softmax (axis=0)
    sm_col = solution.softmax(x, axis=0)
    col_sums = sm_col.sum(axis=0)
    check("columns sum to 1 (axis=0)", np.allclose(col_sums, 1.0),
          f"(got {col_sums})")

    # Numerical stability: large values shouldn't cause overflow
    big = np.array([[1000.0, 1001.0, 1002.0]])
    sm_big = solution.softmax(big, axis=1)
    check("numerical stability with large values", not np.any(np.isnan(sm_big)),
          f"(got {sm_big})")
    check("large values still sum to 1", np.allclose(sm_big.sum(axis=1), 1.0))
except NotImplementedError:
    check("softmax implemented", False, "(NotImplementedError)")
except Exception as e:
    check("softmax runs", False, f"({e})")

# --- Test causal_mask ---
print("\n[Test] causal_mask()")
try:
    scores = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ])
    masked = solution.causal_mask(scores)

    check("returns np.ndarray", isinstance(masked, np.ndarray))
    check("shape preserved", masked.shape == scores.shape)

    # Diagonal and below should be unchanged
    check("diagonal preserved", np.allclose(np.diag(masked), [1, 6, 11, 16]))
    check("below diagonal preserved", np.allclose(masked[2, 0], 9.0))
    check("below diagonal preserved (3,0)", np.allclose(masked[3, 0], 13.0))

    # Above diagonal should be -inf
    check("above diagonal is -inf (0,1)", np.isneginf(masked[0, 1]))
    check("above diagonal is -inf (0,2)", np.isneginf(masked[0, 2]))
    check("above diagonal is -inf (1,2)", np.isneginf(masked[1, 2]))
    check("above diagonal is -inf (2,3)", np.isneginf(masked[2, 3]))

    # All above-diagonal elements
    upper = masked[np.triu_indices(4, k=1)]
    check("all upper triangle is -inf", np.all(np.isneginf(upper)))

    # Original should not be modified
    check("original array not modified", np.allclose(scores[0, 1], 2.0))
except NotImplementedError:
    check("causal_mask implemented", False, "(NotImplementedError)")
except Exception as e:
    check("causal_mask runs", False, f"({e})")

# --- Test softmax + mask integration ---
print("\n[Test] softmax + mask integration")
try:
    scores = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ])
    masked = solution.causal_mask(scores)
    sm = solution.softmax(masked, axis=1)

    check("masked softmax rows sum to 1", np.allclose(sm.sum(axis=1), 1.0),
          f"(got {sm.sum(axis=1)})")

    upper = sm[np.triu_indices(3, k=1)]
    check("upper triangle is 0 after softmax", np.allclose(upper, 0.0),
          f"(got {upper})")

    # First row should only attend to itself
    check("first row attends only to self", np.allclose(sm[0], [1.0, 0.0, 0.0]),
          f"(got {sm[0]})")
except Exception as e:
    check("integration test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

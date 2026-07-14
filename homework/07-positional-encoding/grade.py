# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 07: Positional Encoding."""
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
print("Assignment 07: Positional Encoding")
print("=" * 50)

# --- Test positional_encoding ---
print("\n[Test] positional_encoding()")
try:
    pe = solution.positional_encoding(seq_len=5, d_embed=4)

    check("returns np.ndarray", isinstance(pe, np.ndarray))
    check("shape is (5, 4)", pe.shape == (5, 4), f"(got {pe.shape})")

    # Position 0: sin(0)=0, cos(0)=1 for all dimension pairs
    check("pos 0, dim 0 = sin(0) = 0", np.isclose(pe[0, 0], 0.0, atol=1e-6),
          f"(got {pe[0, 0]})")
    check("pos 0, dim 1 = cos(0) = 1", np.isclose(pe[0, 1], 1.0, atol=1e-6),
          f"(got {pe[0, 1]})")
    check("pos 0, dim 2 = sin(0) = 0", np.isclose(pe[0, 2], 0.0, atol=1e-6),
          f"(got {pe[0, 2]})")
    check("pos 0, dim 3 = cos(0) = 1", np.isclose(pe[0, 3], 1.0, atol=1e-6),
          f"(got {pe[0, 3]})")

    # Position 1: verify first pair
    # dim 0 = sin(1 / 10000^(0/4)) = sin(1/1) = sin(1)
    # dim 1 = cos(1 / 10000^(0/4)) = cos(1)
    check("pos 1, dim 0 = sin(1)", np.isclose(pe[1, 0], np.sin(1.0), atol=1e-6),
          f"(got {pe[1, 0]}, expected {np.sin(1.0)})")
    check("pos 1, dim 1 = cos(1)", np.isclose(pe[1, 1], np.cos(1.0), atol=1e-6),
          f"(got {pe[1, 1]}, expected {np.cos(1.0)})")

    # dim 2,3 use frequency 10000^(2/4) = 100
    freq = 10000 ** (2.0 / 4)
    check("pos 1, dim 2 = sin(1/100)", np.isclose(pe[1, 2], np.sin(1.0 / freq), atol=1e-6),
          f"(got {pe[1, 2]}, expected {np.sin(1.0 / freq)})")
    check("pos 1, dim 3 = cos(1/100)", np.isclose(pe[1, 3], np.cos(1.0 / freq), atol=1e-6),
          f"(got {pe[1, 3]}, expected {np.cos(1.0 / freq)})")

    # Values should be in [-1, 1]
    check("all values in [-1, 1]", np.all(np.abs(pe) <= 1.0 + 1e-6))
except NotImplementedError:
    check("positional_encoding implemented", False, "(NotImplementedError)")
except Exception as e:
    check("positional_encoding runs", False, f"({e})")

# --- Test with different dimensions ---
print("\n[Test] positional_encoding (different sizes)")
try:
    pe_large = solution.positional_encoding(seq_len=10, d_embed=16)
    check("shape is (10, 16)", pe_large.shape == (10, 16))

    pe_odd = solution.positional_encoding(seq_len=3, d_embed=5)
    check("odd d_embed works (3, 5)", pe_odd.shape == (3, 5))
except Exception as e:
    check("different sizes test runs", False, f"({e})")

# --- Test add_positional_encoding ---
print("\n[Test] add_positional_encoding()")
try:
    embeddings = np.ones((4, 4))
    result = solution.add_positional_encoding(embeddings)

    check("returns np.ndarray", isinstance(result, np.ndarray))
    check("shape preserved", result.shape == embeddings.shape)

    pe = solution.positional_encoding(4, 4)
    expected = embeddings + pe
    check("result = embeddings + PE", np.allclose(result, expected))

    # Should differ from original
    check("result differs from input", not np.allclose(result, embeddings))
except NotImplementedError:
    check("add_positional_encoding implemented", False, "(NotImplementedError)")
except Exception as e:
    check("add_positional_encoding runs", False, f"({e})")

# --- Test position sensitivity ---
print("\n[Test] position sensitivity")
try:
    same_word = np.ones((3, 8)) * 0.5
    with_pos = solution.add_positional_encoding(same_word)

    check("pos 0 != pos 1", not np.allclose(with_pos[0], with_pos[1]))
    check("pos 1 != pos 2", not np.allclose(with_pos[1], with_pos[2]))
    check("pos 0 != pos 2", not np.allclose(with_pos[0], with_pos[2]))
except Exception as e:
    check("position sensitivity test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

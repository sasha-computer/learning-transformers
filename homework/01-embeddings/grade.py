# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Grading script for Assignment 01: Embeddings."""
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
print("Assignment 01: Embeddings")
print("=" * 50)

# --- Test create_embeddings ---
print("\n[Test] create_embeddings()")
try:
    emb = solution.create_embeddings()
    check("returns a dict", isinstance(emb, dict))

    check("has at least 5 words", len(emb) >= 5, f"(got {len(emb)})")

    all_arrays = all(isinstance(v, np.ndarray) for v in emb.values())
    check("all values are np.ndarray", all_arrays)

    all_1d = all(v.ndim == 1 for v in emb.values())
    check("all embeddings are 1D", all_1d)

    shapes = set(v.shape[0] for v in emb.values())
    check("all embeddings same length", len(shapes) == 1, f"(got shapes {shapes})")

    check("embedding dim >= 2", min(shapes) >= 2 if shapes else False)
except NotImplementedError:
    check("create_embeddings implemented", False, "(NotImplementedError)")
except Exception as e:
    check("create_embeddings runs", False, f"({e})")

# --- Test cosine_similarity ---
print("\n[Test] cosine_similarity()")
try:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([-1.0, 0.0, 0.0])
    zero = np.array([0.0, 0.0, 0.0])

    sim_same = solution.cosine_similarity(a, b)
    check("identical vectors -> 1.0", abs(sim_same - 1.0) < 1e-6, f"(got {sim_same})")

    sim_orth = solution.cosine_similarity(a, c)
    check("orthogonal vectors -> 0.0", abs(sim_orth) < 1e-6, f"(got {sim_orth})")

    sim_opp = solution.cosine_similarity(a, d)
    check("opposite vectors -> -1.0", abs(sim_opp - (-1.0)) < 1e-6, f"(got {sim_opp})")

    sim_zero = solution.cosine_similarity(a, zero)
    check("zero vector -> 0.0", abs(sim_zero) < 1e-6, f"(got {sim_zero})")

    sim_45 = solution.cosine_similarity(np.array([1.0, 1.0]), np.array([1.0, 0.0]))
    expected = np.cos(np.pi / 4)
    check("45-degree vectors -> cos(45)", abs(sim_45 - expected) < 1e-6, f"(got {sim_45}, expected {expected})")
except NotImplementedError:
    check("cosine_similarity implemented", False, "(NotImplementedError)")
except Exception as e:
    check("cosine_similarity runs", False, f"({e})")

# --- Test semantic relationships ---
print("\n[Test] semantic relationships in embeddings")
try:
    emb = solution.create_embeddings()
    if isinstance(emb, dict) and len(emb) >= 5:
        words = list(emb.keys())
        sims = {}
        for i, w1 in enumerate(words):
            for w2 in words[i + 1:]:
                sims[(w1, w2)] = solution.cosine_similarity(emb[w1], emb[w2])

        max_sim = max(sims.values())
        min_sim = min(sims.values())
        check("some variation in similarities", max_sim - min_sim > 0.01,
              f"(range: {min_sim:.4f} to {max_sim:.4f})")
except Exception as e:
    check("semantic test runs", False, f"({e})")

print(f"\n{'=' * 50}")
print(f"Results: {passed}/{total} passed, {failed} failed")
print("=" * 50)
sys.exit(0 if failed == 0 else 1)

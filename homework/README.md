# Transformer Homework

Build a transformer from scratch, one piece at a time, following the 3Blue1Brown video on attention.

Following Richard Feynman's principle: *"What I cannot create, I do not understand."*

## Assignments

Each assignment folder contains:
- `assignment.md`: the concept, what to implement, what to print, and the main insight
- `solution.py`: scaffold with function signatures and a `__main__` block (you fill in the `TODO`s)
- `grade.py`: automated checker that verifies your implementation

| # | Assignment | Concept | Key numpy ops |
|---|-----------|---------|---------------|
| 01 | [Embeddings](01-embeddings/) | Words → vectors | `np.array`, `np.dot`, `np.linalg.norm` |
| 02 | [Q, K, V Projections](02-qkv-projections/) | Three roles per token | `@` (matmul), `np.random.randn` |
| 03 | [Attention Scores](03-attention-scores/) | Q·Kᵀ, the attention grid | `@`, `.T`, `np.sqrt` |
| 04 | [Softmax + Masking](04-softmax/) | Scores to probabilities, causal mask | `np.exp`, `np.max`, `np.triu` |
| 05 | [Attention Output](05-attention-output/) | Weighted sum of values + residual | `@`, `+` (residual) |
| 06 | [Multi-Head Attention](06-multi-head-attention/) | Parallel heads, summed deltas | loops, `+=` |
| 07 | [Positional Encoding](07-positional-encoding/) | Sinusoidal position vectors | `np.sin`, `np.cos`, `np.arange` |
| 08 | [Transformer Block](08-transformer-block/) | Attention + FFN + residuals + layer norm | everything above |

## How to work through these

1. Read `assignment.md` first: understand the concept and what you're building
2. Open `solution.py`, implement the `TODO` functions
3. Run `uv run solution.py` to see your output and print statements
4. Run `uv run grade.py` to check your implementation
5. Move to the next assignment only when you understand every number you printed

## Running

Each script is self-contained with inline script metadata (`# /// script`). Run with:

```bash
cd homework/01-embeddings
uv run solution.py    # your code with print statements
uv run grade.py       # automated checks
```

No virtual environment setup needed; `uv` handles it automatically.

## Suggested dimensions

Keep everything tiny so matrices fit on screen:
- `d_embed = 4` (embedding dimension)
- `d_qkv = 3` (query/key/value dimension)
- `seq_len = 5` (sequence length)
- `n_heads = 3` (number of attention heads)
- `d_ff = 8` (feed-forward hidden dimension)

## Dependencies

Only `numpy`. No framework hiding the math.

## Progression

```
01 Embeddings
     ↓
02 Q,K,V Projections     ← uses 01's embeddings
     ↓
03 Attention Scores      ← uses 02's Q, K
     ↓
04 Softmax + Masking     ← normalizes 03's scores
     ↓
05 Attention Output      ← combines 02's V with 04's weights
     ↓
06 Multi-Head Attention  ← runs 05 in parallel
     ↓
07 Positional Encoding   ← adds position info before attention
     ↓
08 Transformer Block     ← combines 06 + FFN + layer norm + residuals
```

By assignment 08, you've built a complete transformer block, the same architecture that GPT-3 stacks 96 times.

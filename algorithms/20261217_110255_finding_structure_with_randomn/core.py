import math
import random
from typing import List, Sequence, Tuple

Matrix = List[List[float]]


def _validate_dimensions(A: Matrix, B: Matrix) -> Tuple[int, int, int]:
    """Validate that A (m×n) and B (n×p) can be multiplied. Return (m, n, p)."""
    if not A or not B:
        raise ValueError("Input matrices must be non‑empty.")
    m = len(A)
    n = len(A[0])
    if any(len(row) != n for row in A):
        raise ValueError("All rows of A must have the same length.")
    if any(len(row) != len(B[0]) for row in B):
        # B rows must be consistent, but we check later
        pass
    if any(len(row) != len(B[0]) for row in B):
        raise ValueError("All rows of B must have the same length.")
    if len(B) != n:
        raise ValueError(f"Inner dimensions must match: A is {m}×{n}, B is {len(B)}×{len(B[0])}.")
    p = len(B[0])
    return m, n, p


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Deterministic matrix multiplication (A·B)."""
    m, n, p = _validate_dimensions(A, B)
    # Pre‑compute B columns for speed
    B_cols: List[List[float]] = [[B[row][col] for row in range(n)] for col in range(p)]
    C: Matrix = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        for j in range(p):
            total = 0.0
            Bj = B_cols[j]
            for k in range(n):
                total += Ai[k] * Bj[k]
            C[i][j] = total
    return C


def frobenius_norm(M: Matrix) -> float:
    """Return the Frobenius norm √(Σ_ij M_ij²)."""
    return math.sqrt(sum(x * x for row in M for x in row))


def _column_norms_squared(A: Matrix) -> List[float]:
    """Return list of squared ℓ₂ norms of each column of A."""
    m = len(A)
    n = len(A[0])
    norms = [0.0] * n
    for i in range(m):
        row = A[i]
        for j in range(n):
            norms[j] += row[j] * row[j]
    return norms


def _row_norms_squared(B: Matrix) -> List[float]:
    """Return list of squared ℓ₂ norms of each row of B."""
    return [sum(x * x for x in row) for row in B]


def approx_matmul(A: Matrix, B: Matrix, s: int, seed: int | None = None) -> Matrix:
    """
    Approximate the product C = A·B using the Drineas‑Mahoney‑Muthukrishnan sampling scheme.

    Parameters
    ----------
    A : m×n matrix
    B : n×p matrix
    s : number of samples (positive integer)
    seed : optional random seed for reproducibility

    Returns
    -------
    C_approx : m×p matrix
    """
    if s <= 0:
        raise ValueError("Number of samples 's' must be positive.")
    m, n, p = _validate_dimensions(A, B)

    # Compute column and row squared norms
    col_norms = _column_norms_squared(A)          # length n
    row_norms = _row_norms_squared(B)            # length n

    # Compute sampling probabilities proportional to col_norm * row_norm
    prod = [col_norms[i] * row_norms[i] for i in range(n)]
    total = sum(prod)
    if total == 0.0:
        # All entries are zero; product is zero matrix
        return [[0.0 for _ in range(p)] for _ in range(m)]

    probs = [v / total for v in prod]

    rng = random.Random(seed)

    # Sample indices with replacement according to probs
    sampled_indices = rng.choices(population=range(n), weights=probs, k=s)

    # Build scaled sampled columns and rows
    # C_s (m×s) and R_s (s×p)
    C_s: List[List[float]] = [[0.0 for _ in range(s)] for _ in range(m)]
    R_s: List[List[float]] = [[0.0 for _ in range(p)] for _ in range(s)]

    for t, idx in enumerate(sampled_indices):
        p_i = probs[idx]
        scale = 1.0 / math.sqrt(s * p_i) if p_i > 0 else 0.0
        # Scale column idx of A
        for i in range(m):
            C_s[i][t] = A[i][idx] * scale
        # Scale row idx of B
        for j in range(p):
            R_s[t][j] = B[idx][j] * scale

    # Compute C_approx = C_s · R_s
    C_approx: Matrix = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for t in range(s):
            a_it = C_s[i][t]
            if a_it == 0.0:
                continue
            row_R = R_s[t]
            for j in range(p):
                C_approx[i][j] += a_it * row_R[j]
    return C_approx

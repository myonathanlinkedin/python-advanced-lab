"""
core.py
Pure‑Python implementation of a randomized low‑rank matrix approximation
using the randomized range finder algorithm.

The implementation relies only on the Python standard library and operates
on matrices represented as ``list[list[float]]``.
"""

from __future__ import annotations
import random
import math
from typing import List, Tuple, Callable, Optional

Matrix = List[List[float]]


def generate_random_matrix(rows: int, cols: int, seed: Optional[int] = None) -> Matrix:
    """Generate a dense matrix with i.i.d. standard normal entries."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def mat_transpose(A: Matrix) -> Matrix:
    """Return the transpose of matrix A."""
    if not A:
        return []
    return [list(col) for col in zip(*A)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Matrix multiplication C = A @ B."""
    if not A or not B:
        raise ValueError("Empty matrices are not allowed")
    n, m = len(A), len(A[0])
    p, q = len(B), len(B[0])
    if m != p:
        raise ValueError(f"Incompatible dimensions for multiplication: {n}x{m} * {p}x{q}")
    # Pre‑compute B columns for speed
    B_T = mat_transpose(B)
    C: Matrix = [[sum(A[i][k] * B_T[j][k] for k in range(m)) for j in range(q)] for i in range(n)]
    return C


def mat_subtract(A: Matrix, B: Matrix) -> Matrix:
    """Element‑wise subtraction C = A - B."""
    if len(A) != len(B) or any(len(r1) != len(r2) for r1, r2 in zip(A, B)):
        raise ValueError("Matrix dimensions must agree for subtraction")
    return [[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def frobenius_norm(A: Matrix) -> float:
    """Return the Frobenius norm of matrix A."""
    return math.sqrt(sum(x * x for row in A for x in row))


def _dot(u: List[float], v: List[float]) -> float:
    """Dot product of two vectors."""
    return sum(a * b for a, b in zip(u, v))


def _norm(v: List[float]) -> float:
    """Euclidean norm of a vector."""
    return math.sqrt(_dot(v, v))


def _scale(v: List[float], alpha: float) -> List[float]:
    """Return alpha * v."""
    return [alpha * x for x in v]


def _proj(u: List[float], v: List[float]) -> List[float]:
    """Projection of v onto u (assuming u != 0)."""
    coeff = _dot(u, v) / _dot(u, u)
    return _scale(u, coeff)


def qr_decompose(A: Matrix) -> Tuple[Matrix, Matrix]:
    """
    Compute the thin QR decomposition of A using Modified Gram‑Schmidt.
    Returns (Q, R) where Q has orthonormal columns and R is upper‑triangular.
    """
    if not A:
        raise ValueError("Empty matrix")
    m, n = len(A), len(A[0])
    Q: Matrix = [[0.0] * n for _ in range(m)]
    R: Matrix = [[0.0] * n for _ in range(n)]

    for j in range(n):
        # v = A[:, j]
        v = [A[i][j] for i in range(m)]
        for i in range(j):
            q_i = [Q[row][i] for row in range(m)]
            R[i][j] = _dot(q_i, v)
            proj = _proj(q_i, v)
            v = [v_k - proj_k for v_k, proj_k in zip(v, proj)]
        R[j][j] = _norm(v)
        if R[j][j] == 0.0:
            raise ValueError("Matrix has linearly dependent columns")
        qj = _scale(v, 1.0 / R[j][j])
        for row in range(m):
            Q[row][j] = qj[row]
    return Q, R


def random_range_finder(
    A: Matrix,
    rank: int,
    oversample: int = 5,
    n_iter: int = 2,
    seed: Optional[int] = None,
) -> Matrix:
    """
    Compute an orthonormal matrix Q whose columns approximately span the range of A.
    Parameters
    ----------
    A : Matrix
        Input matrix of size (m, n).
    rank : int
        Target rank k.
    oversample : int, optional
        Additional columns (p) to improve accuracy; default 5.
    n_iter : int, optional
        Number of power iterations (helps with singular value decay); default 2.
    seed : int, optional
        Random seed for reproducibility.
    Returns
    -------
    Q : Matrix
        Orthonormal matrix of size (m, k + p).
    """
    m, n = len(A), len(A[0])
    k = rank + oversample
    # Step 1: draw a random Gaussian test matrix Omega (n x k)
    Omega = generate_random_matrix(n, k, seed=seed)
    # Step 2: form Y = A * Omega
    Y = mat_mul(A, Omega)

    # Power iterations (optional but improves approximation for ill‑conditioned matrices)
    for _ in range(n_iter):
        # Y = A * (A.T * Y)
        AT = mat_transpose(A)
        Y = mat_mul(A, mat_mul(AT, Y))

    # Step 3: orthonormalize Y via QR
    Q, _ = qr_decompose(Y)
    return Q


def approximate_matrix(
    A: Matrix,
    rank: int,
    oversample: int = 5,
    n_iter: int = 2,
    seed: Optional[int] = None,
) -> Matrix:
    """
    Return a rank‑k approximation of A using the randomized range finder.
    The approximation is given by A_approx = Q * (Q.T * A).
    """
    Q = random_range_finder(A, rank, oversample, n_iter, seed)
    QT = mat_transpose(Q)
    B = mat_mul(QT, A)          # (k+p) x n
    A_approx = mat_mul(Q, B)    # m x n
    return A_approx

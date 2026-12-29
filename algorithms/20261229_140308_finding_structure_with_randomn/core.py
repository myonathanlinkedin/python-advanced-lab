from __future__ import annotations
import random
import math
from typing import List, Tuple

Matrix = List[List[float]]
Vector = List[float]


def _dot(u: Vector, v: Vector) -> float:
    return sum(a * b for a, b in zip(u, v))


def _norm(v: Vector) -> float:
    return math.sqrt(_dot(v, v))


def mat_transpose(A: Matrix) -> Matrix:
    if not A:
        return []
    return [list(col) for col in zip(*A)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Multiply A (m×k) by B (k×n) → C (m×n)."""
    if not A or not B:
        return []
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if k != k2:
        raise ValueError("Incompatible dimensions for multiplication")
    B_T = mat_transpose(B)
    return [[_dot(row, col) for col in B_T] for row in A]


def mat_subtract(A: Matrix, B: Matrix) -> Matrix:
    if len(A) != len(B) or any(len(r1) != len(r2) for r1, r2 in zip(A, B)):
        raise ValueError("Matrix dimensions must agree")
    return [[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def frobenius_norm(A: Matrix) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def _get_column(A: Matrix, j: int) -> Vector:
    return [row[j] for row in A]


def _set_column(A: Matrix, j: int, col: Vector) -> None:
    for i, val in enumerate(col):
        A[i][j] = val


def qr_decompose(A: Matrix) -> Tuple[Matrix, Matrix]:
    """
    Modified Gram–Schmidt QR decomposition.
    Returns Q (m×n) with orthonormal columns and R (n×n) upper triangular.
    """
    if not A:
        return [], []
    m, n = len(A), len(A[0])
    Q = [[0.0] * n for _ in range(m)]
    R = [[0.0] * n for _ in range(n)]

    for j in range(n):
        v = _get_column(A, j)[:]
        for i in range(j):
            q_i = _get_column(Q, i)
            r_ij = _dot(q_i, v)
            R[i][j] = r_ij
            v = [v_k - r_ij * q_i_k for v_k, q_i_k in zip(v, q_i)]
        r_jj = _norm(v)
        if r_jj == 0.0:
            raise ValueError("Matrix has linearly dependent columns")
        R[j][j] = r_jj
        q_j = [v_k / r_jj for v_k in v]
        _set_column(Q, j, q_j)
    return Q, R


def random_gaussian_matrix(rows: int, cols: int) -> Matrix:
    return [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def random_projection_approx(
    A: Matrix,
    rank: int,
    oversample: int = 5,
    n_iter: int = 2,
) -> Matrix:
    """
    Compute a low‑rank approximation of A using a randomized range finder.
    Returns Ã ≈ A with rank ≤ rank+oversample.
    """
    if rank < 0:
        raise ValueError("rank must be non‑negative")
    if not A:
        return []
    m, n = len(A), len(A[0])
    l = rank + oversample
    if l > min(m, n):
        l = min(m, n)

    # Step 1: draw a random test matrix Ω
    Omega = random_gaussian_matrix(n, l)

    # Step 2: form Y = A Ω
    Y = mat_mul(A, Omega)

    # Optional power iterations to improve spectral decay
    for _ in range(n_iter):
        Y = mat_mul(A, mat_mul(mat_transpose(A), Y))

    # Step 3: orthonormalize Y → Q
    Q, _ = qr_decompose(Y)

    # Step 4: B = Qᵀ A
    Q_T = mat_transpose(Q)
    B = mat_mul(Q_T, A)

    # Step 5: Ã = Q B
    A_approx = mat_mul(Q, B)
    return A_approx

import random
import math
from typing import List, Tuple

Matrix = List[List[float]]


def random_gaussian_matrix(rows: int, cols: int, seed: int | None = None) -> Matrix:
    """Generate a rows×cols matrix with i.i.d. standard normal entries."""
    if seed is not None:
        random.seed(seed)
    return [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def transpose(A: Matrix) -> Matrix:
    """Return the transpose of matrix A."""
    if not A:
        return []
    return [list(col) for col in zip(*A)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Multiply two matrices A (m×n) and B (n×p) → result (m×p)."""
    if not A or not B:
        raise ValueError("Empty matrices cannot be multiplied")
    m, n = len(A), len(A[0])
    n_b, p = len(B), len(B[0])
    if n != n_b:
        raise ValueError(f"Incompatible dimensions for multiplication: {m}×{n} * {n_b}×{p}")
    # Pre‑compute B columns for speed
    B_T = transpose(B)
    result: Matrix = []
    for i in range(m):
        row_res: List[float] = []
        for j in range(p):
            s = 0.0
            a_row = A[i]
            b_col = B_T[j]
            for k in range(n):
                s += a_row[k] * b_col[k]
            row_res.append(s)
        result.append(row_res)
    return result


def vector_norm(v: List[float]) -> float:
    """Euclidean norm of a vector."""
    return math.sqrt(sum(x * x for x in v))


def scalar_mul_vector(s: float, v: List[float]) -> List[float]:
    return [s * x for x in v]


def add_vectors(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def gram_schmidt_qr(Y: Matrix) -> Matrix:
    """
    Classical Gram‑Schmidt QR factorisation.
    Returns an orthonormal matrix Q with the same dimensions as Y.
    """
    if not Y:
        return []
    m, n = len(Y), len(Y[0])
    Q: Matrix = [[0.0] * n for _ in range(m)]

    for j in range(n):
        # v = Y[:, j]
        v = [Y[i][j] for i in range(m)]
        for i in range(j):
            q_i = [Q[row][i] for row in range(m)]
            proj_coeff = dot(q_i, v)
            v = add_vectors(v, scalar_mul_vector(-proj_coeff, q_i))
        norm_v = vector_norm(v)
        if norm_v < 1e-12:
            # Column is linearly dependent; leave as zero vector.
            for row in range(m):
                Q[row][j] = 0.0
        else:
            for row in range(m):
                Q[row][j] = v[row] / norm_v
    return Q


def frobenius_norm(A: Matrix) -> float:
    """Frobenius norm √(Σ_ij a_ij²)."""
    return math.sqrt(sum(x * x for row in A for x in row))


def approximate_matrix(A: Matrix, rank: int, oversample: int = 5, seed: int | None = None) -> Matrix:
    """
    Randomized low‑rank approximation of A.
    Returns Ã = Q (Qᵀ A) where Q has (rank+oversample) orthonormal columns.
    """
    if not A:
        raise ValueError("Input matrix A must be non‑empty")
    m, n = len(A), len(A[0])
    k = min(rank, min(m, n))
    l = k + oversample

    # Step 1: draw random test matrix Ω ∈ ℝ^{n×l}
    Omega = random_gaussian_matrix(n, l, seed)

    # Step 2: form Y = A Ω  (size m×l)
    Y = mat_mul(A, Omega)

    # Step 3: compute orthonormal basis Q for range(Y) via QR
    Q = gram_schmidt_qr(Y)

    # Step 4: project A onto the subspace spanned by Q
    QT = transpose(Q)
    QT_A = mat_mul(QT, A)          # size l×n
    A_approx = mat_mul(Q, QT_A)    # size m×n
    return A_approx

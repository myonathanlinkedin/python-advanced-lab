from __future__ import annotations
import random
import math
from typing import Tuple
from .types import Matrix, Vector

def _zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]

def transpose(A: Matrix) -> Matrix:
    if not A:
        return []
    rows, cols = len(A), len(A[0])
    return [[A[i][j] for i in range(rows)] for j in range(cols)]

def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Return the product A * B. Raises ValueError on dimension mismatch."""
    if not A or not B:
        raise ValueError("Empty matrices are not supported.")
    m, n = len(A), len(A[0])
    n2, p = len(B), len(B[0])
    if n != n2:
        raise ValueError(f"Incompatible dimensions: {m}x{n} cannot multiply {n2}x{p}")
    result = _zeros(m, p)
    for i in range(m):
        for k in range(n):
            aik = A[i][k]
            for j in range(p):
                result[i][j] += aik * B[k][j]
    return result

def frobenius_norm(A: Matrix) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))

def _dot(u: Vector, v: Vector) -> float:
    return sum(ui * vi for ui, vi in zip(u, v))

def _norm(v: Vector) -> float:
    return math.sqrt(_dot(v, v))

def _scalar_mul(v: Vector, s: float) -> Vector:
    return [s * vi for vi in v]

def _vector_sub(u: Vector, v: Vector) -> Vector:
    return [ui - vi for ui, vi in zip(u, v)]

def qr_decompose(A: Matrix) -> Tuple[Matrix, Matrix]:
    """
    Classical Gram–Schmidt QR decomposition.
    Returns Q (m x k) with orthonormal columns and R (k x k) upper triangular,
    where k = number of columns of A.
    """
    if not A:
        raise ValueError("Empty matrix")
    m, k = len(A), len(A[0])
    Q: Matrix = _zeros(m, k)
    R: Matrix = _zeros(k, k)

    for j in range(k):
        # v = A[:, j]
        v = [A[i][j] for i in range(m)]
        for i in range(j):
            q_i = [Q[row][i] for row in range(m)]
            R[i][j] = _dot(q_i, v)
            proj = _scalar_mul(q_i, R[i][j])
            v = _vector_sub(v, proj)
        R[j][j] = _norm(v)
        if R[j][j] == 0.0:
            # Column is linearly dependent; leave Q column as zero.
            continue
        q_j = _scalar_mul(v, 1.0 / R[j][j])
        for row in range(m):
            Q[row][j] = q_j[row]
    return Q, R

def _gaussian_matrix(rows: int, cols: int) -> Matrix:
    """Generate a rows x cols matrix with i.i.d. N(0,1) entries."""
    return [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]

def _row_echelon(A: Matrix) -> Matrix:
    """Return a copy of A in row‑echelon form (no scaling to make pivots 1)."""
    M = [row[:] for row in A]
    rows, cols = len(M), len(M[0]) if M else 0
    r = 0
    for c in range(cols):
        # Find pivot
        pivot = None
        for i in range(r, rows):
            if abs(M[i][c]) > 1e-12:
                pivot = i
                break
        if pivot is None:
            continue
        # Swap rows
        M[r], M[pivot] = M[pivot], M[r]
        # Eliminate below
        for i in range(r + 1, rows):
            factor = M[i][c] / M[r][c]
            for j in range(c, cols):
                M[i][j] -= factor * M[r][j]
        r += 1
        if r == rows:
            break
    return M

def rank(A: Matrix) -> int:
    """Return the rank of matrix A using row‑echelon form."""
    if not A:
        return 0
    echelon = _row_echelon(A)
    rows, cols = len(echelon), len(echelon[0])
    rank_cnt = 0
    for i in range(rows):
        if any(abs(echelon[i][j]) > 1e-12 for j in range(cols)):
            rank_cnt += 1
    return rank_cnt

def randomized_low_rank_approx(A: Matrix, k: int, p: int = 5, q: int = 2) -> Matrix:
    """
    Compute a rank‑(k+p) approximation of A using a randomized algorithm.
    Parameters
    ----------
    A : Matrix
        Input matrix of size m × n.
    k : int
        Target rank (must satisfy 0 ≤ k ≤ min(m, n)).
    p : int, optional
        Oversampling parameter (default 5).
    q : int, optional
        Number of power iterations (default 2) to improve accuracy.
    Returns
    -------
    A_approx : Matrix
        Approximation of A with rank at most k + p.
    """
    if k < 0:
        raise ValueError("k must be non‑negative")
    m, n = len(A), len(A[0]) if A else 0
    if k > min(m, n):
        raise ValueError("k cannot exceed min(m, n)")

    if k == 0:
        return _zeros(m, n)

    l = k + p  # total number of sampled columns
    # Step 1: draw a random Gaussian test matrix Ω of size n × l
    Omega = _gaussian_matrix(n, l)

    # Step 2: form Y = A Ω
    Y = mat_mul(A, Omega)

    # Step 3: power iterations (optional, improves spectral decay)
    for _ in range(q):
        Y = mat_mul(A, mat_mul(transpose(A), Y))

    # Step 4: compute an orthonormal basis Q for the range of Y via QR
    Q, _ = qr_decompose(Y)  # Q is m × l

    # Step 5: form B = Qᵀ A (size l × n)
    Qt = transpose(Q)
    B = mat_mul(Qt, A)

    # Step 6: reconstruct approximation Ã = Q B
    A_approx = mat_mul(Q, B)

    return A_approx

from __future__ import annotations
import math
import random
from typing import List, Tuple

Matrix = List[List[float]]
Vector = List[float]


def mat_shape(A: Matrix) -> Tuple[int, int]:
    return len(A), len(A[0]) if A else (0, 0)


def mat_zero(m: int, n: int) -> Matrix:
    return [[0.0 for _ in range(n)] for _ in range(m)]


def mat_identity(n: int) -> Matrix:
    I = mat_zero(n, n)
    for i in range(n):
        I[i][i] = 1.0
    return I


def mat_transpose(A: Matrix) -> Matrix:
    m, n = mat_shape(A)
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Return the matrix product A @ B."""
    m, k1 = mat_shape(A)
    k2, n = mat_shape(B)
    if k1 != k2:
        raise ValueError("Incompatible dimensions for multiplication")
    result = mat_zero(m, n)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for l in range(k1):
                s += A[i][l] * B[l][j]
            result[i][j] = s
    return result


def mat_norm_frobenius(A: Matrix) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def mat_norm_2(A: Matrix, iters: int = 20) -> float:
    """Approximate the spectral norm via the power method."""
    m, n = mat_shape(A)
    if m == 0 or n == 0:
        return 0.0
    # start with a random vector
    b = [random.random() for _ in range(n)]
    for _ in range(iters):
        # b = A^T (A b)
        Ab = [sum(A[i][j] * b[j] for j in range(n)) for i in range(m)]
        ATAb = [sum(A[i][j] * Ab[i] for i in range(m)) for j in range(n)]
        norm = math.sqrt(sum(x * x for x in ATAb))
        if norm == 0:
            return 0.0
        b = [x / norm for x in ATAb]
    # Rayleigh quotient
    Ab = [sum(A[i][j] * b[j] for j in range(n)) for i in range(m)]
    return math.sqrt(sum(x * x for x in Ab))


def random_gaussian_matrix(m: int, n: int, mean: float = 0.0, std: float = 1.0) -> Matrix:
    return [[random.gauss(mean, std) for _ in range(n)] for _ in range(m)]


def qr_decomposition(A: Matrix) -> Tuple[Matrix, Matrix]:
    """Classical Gram‑Schmidt QR decomposition (numerically simple, not optimized)."""
    m, n = mat_shape(A)
    Q = mat_zero(m, n)
    R = mat_zero(n, n)
    for k in range(n):
        # v = A[:,k]
        v = [A[i][k] for i in range(m)]
        for j in range(k):
            qj = [Q[i][j] for i in range(m)]
            r = sum(v[i] * qj[i] for i in range(m))
            R[j][k] = r
            v = [v[i] - r * qj[i] for i in range(m)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-12:
            # Linear dependence; set zero column
            R[k][k] = 0.0
            for i in range(m):
                Q[i][k] = 0.0
        else:
            R[k][k] = norm
            for i in range(m):
                Q[i][k] = v[i] / norm
    return Q, R


def randomized_range_finder(A: Matrix, l: int, q: int = 2) -> Matrix:
    """Compute an orthonormal matrix Q whose range approximates that of A."""
    m, n = mat_shape(A)
    # Step 1: draw a Gaussian test matrix
    Omega = random_gaussian_matrix(n, l)
    Y = mat_mul(A, Omega)  # m x l
    # Power iterations (optional)
    for _ in range(q):
        Y = mat_mul(A, mat_mul(mat_transpose(A), Y))
    Q, _ = qr_decomposition(Y)
    return Q


def randomized_svd(A: Matrix, k: int, p: int = 5, q: int = 2) -> Tuple[Matrix, List[float], Matrix]:
    """
    Compute a rank‑k approximation of A using randomized SVD.
    Returns (U, S, Vt) where:
        U is m x k orthonormal,
        S is a list of k singular values (non‑increasing),
        Vt is k x n orthonormal (transpose of V).
    """
    m, n = mat_shape(A)
    l = k + p
    Q = randomized_range_finder(A, l, q)          # m x l
    B = mat_mul(mat_transpose(Q), A)              # l x n
    # Compute deterministic SVD of the small matrix B via simple eigendecomposition
    # B = \tilde{U} Σ V^T
    # Since B is small we can use the power method to obtain singular values/vectors.
    # For clarity we implement a naive SVD based on the eigen‑decomposition of B B^T.
    Bt = mat_transpose(B)
    BBt = mat_mul(B, Bt)                          # l x l
    # Power iteration to obtain top k eigenpairs of BBt
    eigvecs = []
    eigvals = []
    for _ in range(k):
        # Random start
        v = [random.random() for _ in range(l)]
        for _ in range(30):
            w = [sum(BBt[i][j] * v[j] for j in range(l)) for i in range(l)]
            norm = math.sqrt(sum(x * x for x in w))
            if norm == 0:
                break
            v = [x / norm for x in w]
        # Rayleigh quotient
        Av = [sum(BBt[i][j] * v[j] for j in range(l)) for i in range(l)]
        lam = sum(v[i] * Av[i] for i in range(l))
        eigvals.append(lam)
        eigvecs.append(v)
        # Deflate
        outer = [[lam * v[i] * v[j] for j in range(l)] for i in range(l)]
        BBt = [[BBt[i][j] - outer[i][j] for j in range(l)] for i in range(l)]
    # Singular values are sqrt of eigenvalues
    S = [math.sqrt(max(lam, 0.0)) for lam in eigvals]
    # Compute corresponding left singular vectors of B
    Ut_small = eigvecs  # l x k (columns are eigenvectors)
    # Vt = Σ^{-1} Ut_small^T B
    Vt = []
    for i in range(k):
        sigma = S[i] if S[i] > 1e-12 else 1e-12
        row = [sum(Ut_small[j][i] * B[j][col] for j in range(l)) / sigma for col in range(n)]
        Vt.append(row)  # k x n
    # Expand to original space: U = Q @ Ut_small
    U = mat_mul(Q, [[Ut_small[i][j] for j in range(k)] for i in range(l)])  # m x k
    return U, S, Vt


def perturbation_bound(E: Matrix, delta: float) -> float:
    """
    Probabilistic upper bound on the spectral norm of a random perturbation matrix E.
    Assumes entries are independent, zero‑mean, sub‑Gaussian with empirical variance σ².
    The bound follows a Hoeffding‑type inequality:
        ||E||₂ ≤ σ * sqrt(2 (m + n) log(1/δ))
    where m,n are dimensions of E.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0,1)")
    m, n = mat_shape(E)
    if m == 0 or n == 0:
        return 0.0
    # Empirical variance of entries
    flat = [x for row in E for x in row]
    mean = sum(flat) / (m * n)
    var = sum((x - mean) ** 2 for x in flat) / (m * n)
    bound = math.sqrt(2.0 * var * (m + n) * math.log(1.0 / delta))
    return bound

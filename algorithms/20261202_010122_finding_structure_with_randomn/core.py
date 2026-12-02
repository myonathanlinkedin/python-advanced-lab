import math
import random
from typing import List, Tuple

Matrix = List[List[float]]
Vector = List[float]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Multiply matrix A (m×n) by matrix B (n×p) -> (m×p)."""
    m, n = len(A), len(A[0])
    n2, p = len(B), len(B[0])
    if n != n2:
        raise ValueError("Incompatible dimensions for multiplication")
    result = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        for k in range(n):
            aik = Ai[k]
            Bk = B[k]
            for j in range(p):
                result[i][j] += aik * Bk[j]
    return result


def mat_transpose(A: Matrix) -> Matrix:
    """Transpose of matrix A."""
    return [list(col) for col in zip(*A)]


def mat_norm_frobenius(A: Matrix) -> float:
    """Frobenius norm of matrix A."""
    return math.sqrt(sum(x * x for row in A for x in row))


def random_gaussian_matrix(rows: int, cols: int) -> Matrix:
    """Generate a rows×cols matrix with i.i.d. N(0,1) entries."""
    return [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def gram_schmidt(V: Matrix) -> Matrix:
    """Orthonormalize the columns of V using Modified Gram–Schmidt."""
    m, n = len(V), len(V[0])
    Q = [[0.0] * n for _ in range(m)]
    for j in range(n):
        # copy column j
        v = [V[i][j] for i in range(m)]
        for i in range(j):
            q = [Q[row][i] for row in range(m)]
            r = sum(v[k] * q[k] for k in range(m))
            v = [v[k] - r * q[k] for k in range(m)]
        norm = math.sqrt(sum(vk * vk for vk in v))
        if norm < 1e-12:
            raise ValueError("Matrix has linearly dependent columns")
        for i in range(m):
            Q[i][j] = v[i] / norm
    return Q


def power_iteration(
    A: Matrix, max_iter: int = 1000, tol: float = 1e-10
) -> Tuple[float, Vector]:
    """Return dominant eigenvalue and eigenvector of symmetric matrix A."""
    n = len(A)
    b = [random.random() for _ in range(n)]
    # normalize
    norm = math.sqrt(sum(x * x for x in b))
    b = [x / norm for x in b]

    eigenvalue = 0.0
    for _ in range(max_iter):
        # multiply
        Ab = [sum(A[i][j] * b[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in Ab))
        if norm == 0:
            break
        b_next = [x / norm for x in Ab]
        # Rayleigh quotient
        eigenvalue_next = sum(b_next[i] * sum(A[i][j] * b_next[j] for j in range(n)) for i in range(n))
        if abs(eigenvalue_next - eigenvalue) < tol:
            b = b_next
            eigenvalue = eigenvalue_next
            break
        b = b_next
        eigenvalue = eigenvalue_next
    return eigenvalue, b


def deflate_symmetric(A: Matrix, eigenvalue: float, eigenvector: Vector) -> Matrix:
    """Deflate symmetric matrix A by removing rank‑1 component λ vvᵀ."""
    n = len(A)
    for i in range(n):
        for j in range(n):
            A[i][j] -= eigenvalue * eigenvector[i] * eigenvector[j]
    return A


def eigendecompose_symmetric(A: Matrix, k: int) -> Tuple[List[float], List[Vector]]:
    """Compute top‑k eigenpairs of symmetric matrix A using power iteration with deflation."""
    n = len(A)
    if k > n:
        raise ValueError("k cannot exceed matrix dimension")
    # make a deep copy because we will modify A
    B = [row[:] for row in A]
    eigenvalues: List[float] = []
    eigenvectors: List[Vector] = []
    for _ in range(k):
        lam, vec = power_iteration(B)
        eigenvalues.append(lam)
        eigenvectors.append(vec)
        B = deflate_symmetric(B, lam, vec)
    return eigenvalues, eigenvectors


def randomized_svd(
    A: Matrix, k: int, p: int = 5, q: int = 2
) -> Tuple[Matrix, List[float], Matrix]:
    """
    Compute an approximate rank‑k SVD of A using the randomized algorithm.

    Returns (U, S, Vt) where:
        U is m×k with orthonormal columns,
        S is a list of k singular values (non‑increasing),
        Vt is k×n with orthonormal rows.
    """
    m, n = len(A), len(A[0])
    if k <= 0 or k > min(m, n):
        raise ValueError("Invalid target rank")
    l = k + p  # oversampled dimension

    # Stage A: sample range
    Omega = random_gaussian_matrix(n, l)          # n×l
    Y = mat_mul(A, Omega)                         # m×l
    for _ in range(q):
        Y = mat_mul(A, mat_mul(mat_transpose(A), Y))  # power iterations

    Q = gram_schmidt(Y)                           # m×l orthonormal

    # Stage B: project to small matrix
    B = mat_mul(mat_transpose(Q), A)               # l×n

    # Compute SVD of small B via eigen‑decomposition of B Bᵀ
    BBt = mat_mul(B, mat_transpose(B))            # l×l symmetric
    eig_vals, eig_vecs = eigendecompose_symmetric(BBt, k)

    # Singular values are sqrt of eigenvalues (ensure non‑negative)
    singular_vals = [math.sqrt(max(ev, 0.0)) for ev in eig_vals]

    # Left singular vectors of B (size l×k)
    U_tilde = [vec for vec in eig_vecs]            # each column is eigenvector

    # Compute Vt = Σ⁻¹ U_tildeᵀ B
    Vt: Matrix = []
    for i in range(k):
        sigma = singular_vals[i] if singular_vals[i] > 1e-12 else 1e-12
        # row i of Vt = (1/σ) * (U_tilde[:,i]ᵀ B)
        ui = [U_tilde[row][i] for row in range(l)]  # length l
        row = []
        for col in range(n):
            dot = sum(ui[t] * B[t][col] for t in range(l))
            row.append(dot / sigma)
        Vt.append(row)  # shape k×n

    # Form final U = Q * U_tilde
    U: Matrix = [[0.0 for _ in range(k)] for _ in range(m)]
    for i in range(m):
        for j in range(k):
            U[i][j] = sum(Q[i][t] * U_tilde[t][j] for t in range(l))

    return U, singular_vals, Vt


def reconstruct_from_svd(U: Matrix, S: List[float], Vt: Matrix) -> Matrix:
    """Reconstruct matrix from its (approximate) SVD."""
    m, k = len(U), len(S)
    n = len(Vt[0])
    # Compute U * Σ
    US = [[U[i][j] * S[j] for j in range(k)] for i in range(m)]
    # Multiply (U Σ) * Vt
    return mat_mul(US, Vt)

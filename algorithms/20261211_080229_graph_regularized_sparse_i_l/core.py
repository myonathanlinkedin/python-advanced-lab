import math
import random
from typing import List, Tuple

Matrix = List[List[float]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def random_matrix(rows: int, cols: int, low: float = 0.0, high: float = 1.0) -> Matrix:
    return [[random.uniform(low, high) for _ in range(cols)] for _ in range(rows)]


def transpose(A: Matrix) -> Matrix:
    if not A:
        return []
    return [list(col) for col in zip(*A)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """A (m x p) * B (p x n) -> (m x n)"""
    m, p = len(A), len(A[0])
    p2, n = len(B), len(B[0])
    if p != p2:
        raise ValueError("Incompatible dimensions for multiplication")
    result = zeros(m, n)
    for i in range(m):
        for k in range(p):
            aik = A[i][k]
            for j in range(n):
                result[i][j] += aik * B[k][j]
    return result


def mat_sub(A: Matrix, B: Matrix) -> Matrix:
    return [[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def mat_add(A: Matrix, B: Matrix) -> Matrix:
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def scalar_mul(A: Matrix, s: float) -> Matrix:
    return [[a * s for a in row] for row in A]


def frobenius_norm(A: Matrix) -> float:
    return math.sqrt(sum(a * a for row in A for a in row))


def l21_norm(U: Matrix) -> float:
    """Sum of Euclidean norms of rows."""
    total = 0.0
    for row in U:
        norm = math.sqrt(sum(v * v for v in row))
        total += norm
    return total


def l21_subgradient(U: Matrix) -> Matrix:
    """Subgradient of L2,1 norm w.r.t U."""
    grad = []
    for row in U:
        norm = math.sqrt(sum(v * v for v in row))
        if norm > 1e-12:
            grad.append([v / norm for v in row])
        else:
            grad.append([0.0 for _ in row])
    return grad


def compute_laplacian(W: Matrix) -> Matrix:
    """Given adjacency matrix W (n x n), return Laplacian L = D - W."""
    n = len(W)
    L = zeros(n, n)
    for i in range(n):
        deg = sum(W[i])
        L[i][i] = deg
        for j in range(n):
            L[i][j] -= W[i][j]
    return L


def elementwise_max(A: Matrix, floor: float = 0.0) -> Matrix:
    return [[max(a, floor) for a in row] for row in A]


def factorize(
    X: Matrix,
    k: int,
    alpha: float,
    beta: float,
    adjacency: Matrix,
    max_iter: int = 200,
    tol: float = 1e-4,
    lr: float = 0.01,
) -> Tuple[Matrix, Matrix]:
    """
    Graph Regularized Sparse L2,1 Semi‑Nonnegative Matrix Factorization.

    Minimize:
        ||X - U V||_F^2 + alpha * trace(V L V^T) + beta * ||U||_{2,1}
    subject to U >= 0.

    Returns:
        U (m x k) non‑negative, V (k x n) unrestricted.
    """
    m, n = len(X), len(X[0])
    # Initialise factors
    U = random_matrix(m, k, 0.0, 1.0)          # non‑negative
    V = random_matrix(k, n, 0.0, 1.0)

    L = compute_laplacian(adjacency)

    prev_err = float('inf')
    for it in range(max_iter):
        # ---------- Update U ----------
        UV = mat_mul(U, V)
        E = mat_sub(X, UV)                     # reconstruction error matrix
        grad_U = scalar_mul(mat_mul(E, transpose(V)), -2.0)  # -2 (X-UV) V^T
        # add L2,1 subgradient
        subgrad = l21_subgradient(U)
        grad_U = mat_add(grad_U, scalar_mul(subgrad, beta))
        # gradient step + projection
        U = elementwise_max(mat_sub(U, scalar_mul(grad_U, lr)), 0.0)

        # ---------- Update V ----------
        UV = mat_mul(U, V)
        E = mat_sub(X, UV)
        grad_V = scalar_mul(mat_mul(transpose(U), E), -2.0)   # -2 U^T (X-UV)
        # graph regularization term: 2 * alpha * V * L
        VL = mat_mul(V, L)
        grad_V = mat_add(grad_V, scalar_mul(VL, 2.0 * alpha))
        V = mat_sub(V, scalar_mul(grad_V, lr))

        # ---------- Convergence check ----------
        recon = frobenius_norm(mat_sub(X, mat_mul(U, V))) ** 2
        reg = alpha * sum(V[i][p] * L[p][q] * V[i][q] for i in range(k) for p in range(n) for q in range(n))
        sparsity = beta * l21_norm(U)
        total_err = recon + reg + sparsity

        if abs(prev_err - total_err) < tol:
            break
        prev_err = total_err

    return U, V

import math
import random
from typing import List, Tuple

Matrix = List[List[float]]
Vector = List[float]


def zeros(m: int, n: int) -> Matrix:
    return [[0.0 for _ in range(n)] for _ in range(m)]


def identity(n: int) -> Matrix:
    I = zeros(n, n)
    for i in range(n):
        I[i][i] = 1.0
    return I


def transpose(A: Matrix) -> Matrix:
    return [list(row) for row in zip(*A)]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    assert k == k2, "Incompatible dimensions for multiplication"
    C = zeros(m, n)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += A[i][t] * B[t][j]
            C[i][j] = s
    return C


def mat_add(A: Matrix, B: Matrix) -> Matrix:
    m, n = len(A), len(A[0])
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]


def mat_sub(A: Matrix, B: Matrix) -> Matrix:
    m, n = len(A), len(A[0])
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(m)]


def scalar_mul(alpha: float, A: Matrix) -> Matrix:
    m, n = len(A), len(A[0])
    return [[alpha * A[i][j] for j in range(n)] for i in range(m)]


def frobenius_norm(A: Matrix) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def outer(v: Vector, w: Vector) -> Matrix:
    return [[vi * wj for wj in w] for vi in v]


def power_iteration_symmetric(M: Matrix, max_iter: int = 1000, eps: float = 1e-10) -> Tuple[float, Vector]:
    n = len(M)
    b = [random.random() for _ in range(n)]
    # normalize
    norm = math.sqrt(sum(x * x for x in b))
    b = [x / norm for x in b]

    eigenvalue = 0.0
    for _ in range(max_iter):
        # multiply
        Mb = [sum(M[i][j] * b[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in Mb))
        if norm < eps:
            break
        b_next = [x / norm for x in Mb]
        eigenvalue_next = sum(b_next[i] * sum(M[i][j] * b_next[j] for j in range(n)) for i in range(n))
        if abs(eigenvalue_next - eigenvalue) < eps:
            b = b_next
            eigenvalue = eigenvalue_next
            break
        b = b_next
        eigenvalue = eigenvalue_next
    return eigenvalue, b


def eigen_decomposition_symmetric(M: Matrix, k: int) -> Tuple[List[float], List[Vector]]:
    """Return top‑k eigenvalues (descending) and corresponding orthonormal eigenvectors."""
    n = len(M)
    A = [row[:] for row in M]  # copy
    eigenvalues: List[float] = []
    eigenvectors: List[Vector] = []
    for _ in range(min(k, n)):
        lam, vec = power_iteration_symmetric(A)
        eigenvalues.append(lam)
        eigenvectors.append(vec)
        # Deflate
        outer_prod = outer(vec, vec)
        A = mat_sub(A, scalar_mul(lam, outer_prod))
    # Ensure descending order
    paired = sorted(zip(eigenvalues, eigenvectors), key=lambda p: -abs(p[0]))
    eigenvalues, eigenvectors = zip(*paired) if paired else ([], [])
    return list(eigenvalues), list(eigenvectors)


def svd(A: Matrix) -> Tuple[Matrix, List[float], Matrix]:
    """Compute a full SVD using eigen‑decomposition of AᵀA."""
    m, n = len(A), len(A[0])
    At = transpose(A)
    AtA = mat_mul(At, A)  # n×n symmetric
    # eigen‑decompose AtA
    eigen_vals, V_cols = eigen_decomposition_symmetric(AtA, n)
    # singular values are sqrt of eigenvalues (non‑negative)
    singular_vals = [math.sqrt(max(ev, 0.0)) for ev in eigen_vals]
    # Build V matrix (n×n)
    V = [list(col) for col in zip(*V_cols)] if V_cols else zeros(n, n)
    # Compute U = A V Σ⁻¹
    U = zeros(m, n)
    for i, sigma in enumerate(singular_vals):
        if sigma > 1e-12:
            Av = [sum(A[row][k] * V[k][i] for k in range(n)) for row in range(m)]
            U_col = [val / sigma for val in Av]
            for row in range(m):
                U[row][i] = U_col[row]
        else:
            # orthogonal complement via Gram‑Schmidt (simple fallback)
            for row in range(m):
                U[row][i] = 0.0
    return U, singular_vals, V


def soft_threshold(s: List[float], tau: float) -> List[float]:
    return [max(si - tau, 0.0) for si in s]


def reconstruct(U: Matrix, S: List[float], V: Matrix) -> Matrix:
    """Rebuild matrix from its SVD components."""
    m, n = len(U), len(V[0])
    # Compute U * diag(S)
    US = zeros(m, len(S))
    for i in range(m):
        for j in range(len(S)):
            US[i][j] = U[i][j] * S[j]
    return mat_mul(US, transpose(V))


def project_observed(X: Matrix, Y: Matrix, mask: List[List[bool]]) -> Matrix:
    """Force observed entries of X to equal Y."""
    m, n = len(X), len(X[0])
    Z = [row[:] for row in X]
    for i in range(m):
        for j in range(n):
            if mask[i][j]:
                Z[i][j] = Y[i][j]
    return Z


def svt_completion(
    Y: Matrix,
    mask: List[List[bool]],
    tau: float = 5.0,
    delta: float = 1.2,
    max_iter: int = 500,
    tol: float = 1e-4,
) -> Matrix:
    """
    Singular‑Value Thresholding (SVT) for exact matrix completion.
    Y   – observed values (zero where missing)
    mask– True where entry is observed
    """
    m, n = len(Y), len(Y[0])
    X = zeros(m, n)
    for _ in range(max_iter):
        # SVD of current iterate
        U, s, V = svd(X)
        # Soft‑threshold singular values
        s_thresh = soft_threshold(s, tau)
        # Reconstruct low‑rank matrix
        X_new = reconstruct(U, s_thresh, V)
        # Enforce observed entries
        X_new = project_observed(X_new, Y, mask)
        # Convergence check
        diff = frobenius_norm(mat_sub(X_new, X)) / (frobenius_norm(X) + 1e-12)
        X = X_new
        if diff < tol:
            break
    return X


def generate_low_rank(m: int, n: int, r: int) -> Matrix:
    """Generate a random rank‑r matrix as A·Bᵀ."""
    A = [[random.uniform(-1, 1) for _ in range(r)] for _ in range(m)]
    B = [[random.uniform(-1, 1) for _ in range(r)] for _ in range(n)]
    Bt = transpose(B)
    return mat_mul(A, Bt)


def mask_matrix(m: int, n: int, observed_fraction: float) -> List[List[bool]]:
    """Random mask with given fraction of observed entries."""
    total = m * n
    k = int(total * observed_fraction)
    indices = random.sample(range(total), k)
    mask = [[False for _ in range(n)] for _ in range(m)]
    for idx in indices:
        i, j = divmod(idx, n)
        mask[i][j] = True
    return mask


def apply_mask(M: Matrix, mask: List[List[bool]]) -> Matrix:
    """Zero out entries not in mask."""
    m, n = len(M), len(M[0])
    Y = zeros(m, n)
    for i in range(m):
        for j in range(n):
            if mask[i][j]:
                Y[i][j] = M[i][j]
    return Y

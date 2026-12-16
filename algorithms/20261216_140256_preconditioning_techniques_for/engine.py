from __future__ import annotations
from typing import List, Tuple
import math

from .types import Matrix, SylvesterProblem, Preconditioner

# ----------------------------------------------------------------------
# Basic dense matrix utilities (pure Python, no external deps)
# ----------------------------------------------------------------------
def mat_shape(M: Matrix) -> Tuple[int, int]:
    return (len(M), len(M[0]) if M else 0)

def mat_zero(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]

def mat_identity(n: int) -> Matrix:
    I = mat_zero(n, n)
    for i in range(n):
        I[i][i] = 1.0
    return I

def mat_copy(M: Matrix) -> Matrix:
    return [row[:] for row in M]

def mat_transpose(M: Matrix) -> Matrix:
    rows, cols = mat_shape(M)
    return [[M[i][j] for i in range(rows)] for j in range(cols)]

def mat_scalar_mul(alpha: float, M: Matrix) -> Matrix:
    rows, cols = mat_shape(M)
    return [[alpha * M[i][j] for j in range(cols)] for i in range(rows)]

def mat_add(A: Matrix, B: Matrix) -> Matrix:
    rows, cols = mat_shape(A)
    return [[A[i][j] + B[i][j] for j in range(cols)] for i in range(rows)]

def mat_sub(A: Matrix, B: Matrix) -> Matrix:
    rows, cols = mat_shape(A)
    return [[A[i][j] - B[i][j] for j in range(cols)] for i in range(rows)]

def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    a_rows, a_cols = mat_shape(A)
    b_rows, b_cols = mat_shape(B)
    if a_cols != b_rows:
        raise ValueError("Incompatible dimensions for multiplication")
    C = mat_zero(a_rows, b_cols)
    for i in range(a_rows):
        for k in range(a_cols):
            aik = A[i][k]
            if aik == 0.0:
                continue
            for j in range(b_cols):
                C[i][j] += aik * B[k][j]
    return C

def diag_from_vector(v: List[float]) -> Matrix:
    n = len(v)
    D = mat_zero(n, n)
    for i in range(n):
        D[i][i] = v[i]
    return D

def vector_inf_norm(v: List[float]) -> float:
    return max(abs(x) for x in v) if v else 0.0

def matrix_inf_norm(M: Matrix) -> float:
    return max(sum(abs(x) for x in row) for row in M) if M else 0.0

# ----------------------------------------------------------------------
# Kronecker product and linear system utilities
# ----------------------------------------------------------------------
def kron(A: Matrix, B: Matrix) -> Matrix:
    """Kronecker product A ⊗ B."""
    a_rows, a_cols = mat_shape(A)
    b_rows, b_cols = mat_shape(B)
    K = mat_zero(a_rows * b_rows, a_cols * b_cols)
    for i in range(a_rows):
        for j in range(a_cols):
            aij = A[i][j]
            for p in range(b_rows):
                for q in range(b_cols):
                    K[i * b_rows + p][j * b_cols + q] = aij * B[p][q]
    return K

def vec_from_matrix(M: Matrix) -> List[float]:
    """Column‑major vectorisation (vec)."""
    rows, cols = mat_shape(M)
    v: List[float] = []
    for j in range(cols):
        for i in range(rows):
            v.append(M[i][j])
    return v

def matrix_from_vec(v: List[float], rows: int, cols: int) -> Matrix:
    """Inverse of vec_from_matrix (column‑major)."""
    if len(v) != rows * cols:
        raise ValueError("Vector length does not match target shape")
    M = mat_zero(rows, cols)
    idx = 0
    for j in range(cols):
        for i in range(rows):
            M[i][j] = v[idx]
            idx += 1
    return M

# ----------------------------------------------------------------------
# Simple Gaussian elimination with partial pivoting (dense)
# ----------------------------------------------------------------------
def gauss_solve(A: Matrix, b: List[float]) -> List[float]:
    """Solve A·x = b for a square, non‑singular matrix A."""
    n = len(A)
    # Build augmented matrix
    M = [row[:] + [b[i]] for i, row in enumerate(A)]

    # Forward elimination
    for k in range(n):
        # Partial pivot
        max_row = max(range(k, n), key=lambda r: abs(M[r][k]))
        if abs(M[max_row][k]) < 1e-12:
            raise ValueError("Matrix is singular to working precision")
        if max_row != k:
            M[k], M[max_row] = M[max_row], M[k]

        pivot = M[k][k]
        for j in range(k, n + 1):
            M[k][j] /= pivot

        for i in range(k + 1, n):
            factor = M[i][k]
            if factor == 0.0:
                continue
            for j in range(k, n + 1):
                M[i][j] -= factor * M[k][j]

    # Back substitution
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
    return x

# ----------------------------------------------------------------------
# Preconditioning utilities (simple diagonal scaling)
# ----------------------------------------------------------------------
def compute_diagonal_preconditioner(prob: SylvesterProblem) -> Preconditioner:
    """
    Compute a left and right diagonal scaling that balances the
    infinity‑norm of the rows of A and C (left) and the columns of
    B and D (right).  The scaling vectors are guaranteed to be positive.
    """
    # Left scaling: based on row norms of [A; C]
    rows_A, _ = mat_shape(prob.A)
    rows_C, _ = mat_shape(prob.C)
    left_norms: List[float] = []
    for i in range(rows_A):
        left_norms.append(sum(abs(x) for x in prob.A[i]))
    for i in range(rows_C):
        left_norms.append(sum(abs(x) for x in prob.C[i]))
    L = [1.0 / (norm if norm > 0 else 1.0) for norm in left_norms[:rows_A]]

    # Right scaling: based on column norms of [B; D]
    _, cols_B = mat_shape(prob.B)
    _, cols_D = mat_shape(prob.D)
    right_norms: List[float] = [0.0] * max(cols_B, cols_D)
    for j in range(cols_B):
        right_norms[j] += sum(abs(prob.B[i][j]) for i in range(rows_A))
    for j in range(cols_D):
        right_norms[j] += sum(abs(prob.D[i][j]) for i in range(rows_C))
    R = [1.0 / (norm if norm > 0 else 1.0) for norm in right_norms[:cols_B]]

    return Preconditioner(L=L, R=R)

def apply_preconditioner(prob: SylvesterProblem, pre: Preconditioner) -> SylvesterProblem:
    """
    Apply diagonal scaling:
        L·A·X·Bᵀ·R + L·C·X·Dᵀ·R = L·E·R
    The unknown X is unchanged; the scaling is absorbed into the
    coefficient matrices and RHS.
    """
    L_mat = diag_from_vector(pre.L)
    R_mat = diag_from_vector(pre.R)

    # Compute L·A and L·C
    LA = mat_mul(L_mat, prob.A)
    LC = mat_mul(L_mat, prob.C)

    # Compute Bᵀ·R and Dᵀ·R
    BT_R = mat_mul(mat_transpose(prob.B), R_mat)
    DT_R = mat_mul(mat_transpose(prob.D), R_mat)

    # New RHS
    LE_R = mat_mul(mat_mul(L_mat, prob.E), R_mat)

    return SylvesterProblem(A=LA, B=BT_R, C=LC, D=DT_R, E=LE_R)

# ----------------------------------------------------------------------
# Solver for the generalized Sylvester equation
# ----------------------------------------------------------------------
def solve_generalized_sylvester(prob: SylvesterProblem) -> Matrix:
    """
    Solve A·X·Bᵀ + C·X·Dᵀ = E using the Kronecker formulation:
        (Bᵀ ⊗ A + Dᵀ ⊗ C)·vec(X) = vec(E)
    """
    # Dimensions
    m, n = mat_shape(prob.A)          # A is m×m (square for simplicity)
    p, q = mat_shape(prob.B)          # B is p×p (square)
    # In the classic Sylvester setting m == n and p == q, but we keep it generic.
    # Build coefficient matrix K
    K1 = kron(mat_transpose(prob.B), prob.A)
    K2 = kron(mat_transpose(prob.D), prob.C)
    K = mat_add(K1, K2)

    # Right‑hand side vector
    b = vec_from_matrix(prob.E)

    # Solve linear system
    x_vec = gauss_solve(K, b)

    # Reshape solution back to matrix X (size m×p)
    X = matrix_from_vec(x_vec, m, p)
    return X

def solve_preconditioned(prob: SylvesterProblem) -> Matrix:
    """
    Compute a diagonal preconditioner, apply it, solve the transformed
    system, and return the solution of the original equation (which is
    identical to the solution of the transformed one because we only
    scaled the equation, not the unknown).
    """
    pre = compute_diagonal_preconditioner(prob)
    prob_pc = apply_preconditioner(prob, pre)
    X = solve_generalized_sylvester(prob_pc)
    return X

def residual_norm(prob: SylvesterProblem, X: Matrix) -> float:
    """Compute the infinity‑norm of the residual of the Sylvester equation."""
    term1 = mat_mul(mat_mul(prob.A, X), mat_transpose(prob.B))
    term2 = mat_mul(mat_mul(prob.C, X), mat_transpose(prob.D))
    lhs = mat_add(term1, term2)
    res = mat_sub(lhs, prob.E)
    return matrix_inf_norm(res)

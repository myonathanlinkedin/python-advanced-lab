from __future__ import annotations
from typing import List, Tuple
import math

Vector = List[float]
Matrix = List[List[float]]


def mat_vec_mul(A: Matrix, x: Vector) -> Vector:
    """Multiply matrix A (m×n) by vector x (n)."""
    return [sum(aij * xj for aij, xj in zip(row, x)) for row in A]


def mat_add(A: Matrix, B: Matrix) -> Matrix:
    """Element‑wise addition of two matrices of the same shape."""
    return [[aij + bij for aij, bij in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def vec_add(a: Vector, b: Vector) -> Vector:
    """Element‑wise addition of two vectors."""
    return [ai + bi for ai, bi in zip(a, b)]


def identity(n: int) -> Matrix:
    """Return n×n identity matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def diag_sign(y: Vector) -> Matrix:
    """Return diagonal matrix with sign(y_i) on the diagonal."""
    return [[float(math.copysign(1.0, yi)) if i == j and yi != 0.0 else 0.0
             for j in range(len(y))] for i, yi in enumerate(y)]


def mat_sub(A: Matrix, B: Matrix) -> Matrix:
    """Return A - B."""
    return [[aij - bij for aij, bij in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def solve_linear_system(A: Matrix, b: Vector) -> Vector:
    """
    Solve Ax = b using Gaussian elimination with partial pivoting.
    Raises ValueError if the matrix is singular.
    """
    n = len(A)
    # Build augmented matrix
    M = [row[:] + [bv] for row, bv in zip(A, b)]

    for k in range(n):
        # Partial pivot
        max_row = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[max_row][k]) < 1e-12:
            raise ValueError("Singular matrix encountered in linear solve.")
        if max_row != k:
            M[k], M[max_row] = M[max_row], M[k]

        # Eliminate
        pivot = M[k][k]
        for j in range(k, n + 1):
            M[k][j] /= pivot
        for i in range(n):
            if i != k:
                factor = M[i][k]
                for j in range(k, n + 1):
                    M[i][j] -= factor * M[k][j]

    return [M[i][-1] for i in range(n)]


def abs_normal_solve(c: Vector, Z: Matrix, L: Matrix, x: Vector,
                     tol: float = 1e-9, max_iter: int = 100) -> Vector:
    """
    Solve the abs‑normal form y = c + Z·x + L·|y| for y.
    Returns the vector y that satisfies the equation within tolerance.
    """
    # Compute a = c + Z·x
    a = vec_add(c, mat_vec_mul(Z, x))
    m = len(c)
    y = a[:]  # initial guess

    I = identity(m)

    for _ in range(max_iter):
        S = diag_sign(y)
        M = mat_sub(I, mat_mul(L, S))
        try:
            y_new = solve_linear_system(M, a)
        except ValueError as e:
            raise ValueError(f"Iteration failed: {e}")

        # Convergence test
        if max(abs(yn - yo) for yn, yo in zip(y_new, y)) < tol:
            return y_new
        y = y_new

    raise RuntimeError("abs_normal_solve did not converge within the allowed iterations.")


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    """Matrix multiplication A·B."""
    n, p = len(A), len(B[0])
    result = [[0.0 for _ in range(p)] for _ in range(len(A))]
    for i, row in enumerate(A):
        for k, aik in enumerate(row):
            if aik != 0.0:
                bk = B[k]
                for j, bkj in enumerate(bk):
                    result[i][j] += aik * bkj
    return result


__all__ = [
    "Vector",
    "Matrix",
    "abs_normal_solve",
    "solve_linear_system",
    "mat_vec_mul",
    "mat_mul",
    "identity",
]

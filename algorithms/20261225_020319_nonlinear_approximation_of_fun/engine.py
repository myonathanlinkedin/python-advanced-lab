from __future__ import annotations
from typing import List, Callable
import math

Matrix = List[List[float]]
Vector = List[float]
BasisFunction = Callable[[float], float]

EPS = 1e-12

def mat_transpose(A: Matrix) -> Matrix:
    return [list(row) for row in zip(*A)]

def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    m, n = len(A), len(A[0])
    p = len(B[0])
    result: Matrix = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for k in range(n):
            aik = A[i][k]
            for j in range(p):
                result[i][j] += aik * B[k][j]
    return result

def mat_vec_mul(A: Matrix, x: Vector) -> Vector:
    m = len(A)
    n = len(A[0])
    result: Vector = [0.0] * m
    for i in range(m):
        s = 0.0
        for j in range(n):
            s += A[i][j] * x[j]
        result[i] = s
    return result

def solve_linear_system(A: Matrix, b: Vector) -> Vector:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(A)
    # Augment matrix
    M: Matrix = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        # Partial pivot
        max_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[max_row][i]) < EPS:
            raise ValueError("Matrix is singular or nearly singular.")
        if max_row != i:
            M[i], M[max_row] = M[max_row], M[i]
        # Normalize pivot row
        pivot = M[i][i]
        for j in range(i, n + 1):
            M[i][j] /= pivot
        # Eliminate below
        for r in range(i + 1, n):
            factor = M[r][i]
            for c in range(i, n + 1):
                M[r][c] -= factor * M[i][c]
    # Back substitution
    x: Vector = [0.0] * n
    for i in reversed(range(n)):
        x[i] = M[i][n]
        for j in range(i + 1, n):
            x[i] -= M[i][j] * x[j]
    return x

def nnls(A: Matrix, b: Vector) -> Vector:
    """Nonnegative Least Squares solver (Lawson & Hanson algorithm)."""
    m = len(A)
    n = len(A[0])
    x: Vector = [0.0] * n
    passive: List[int] = []
    active: List[int] = list(range(n))
    At = mat_transpose(A)
    r = [b[i] - sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]
    while True:
        # Compute gradient
        g = [sum(At[j][i] * r[j] for j in range(m)) for i in range(n)]
        # Find index in active set with positive gradient
        max_grad = -1.0
        t = -1
        for j in active:
            if g[j] > max_grad:
                max_grad = g[j]
                t = j
        if t == -1 or max_grad <= EPS:
            break
        # Move t from active to passive
        active.remove(t)
        passive.append(t)
        # Solve least squares on passive set
        while True:
            Ap = [[A[i][j] for j in passive] for i in range(m)]
            bp = b
            try:
                w = solve_linear_system(mat_mul(mat_transpose(Ap), Ap), mat_vec_mul(mat_transpose(Ap), bp))
            except ValueError:
                w = [0.0] * len(passive)
            # Check for nonnegative
            if all(wi >= -EPS for wi in w):
                # Update x
                for idx, j in enumerate(passive):
                    x[j] = w[idx]
                break
            # Find alpha
            alpha = float('inf')
            for idx, j in enumerate(passive):
                if w[idx] < 0:
                    alpha_candidate = x[j] / (x[j] - w[idx])
                    if alpha_candidate < alpha:
                        alpha = alpha_candidate
            # Update x
            for idx, j in enumerate(passive):
                x[j] = x[j] + alpha * (w[idx] - x[j])
            # Zero out small negatives and move back to active
            for idx, j in enumerate(passive):
                if x[j] <= EPS:
                    x[j] = 0.0
                    active.append(j)
            passive = [j for j in passive if x[j] > EPS]
        # Update residual
        r = [b[i] - sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]
    return x

def approximate_function(func: Callable[[float], float],
                         basis_funcs: List[BasisFunction],
                         xs: List[float]) -> Vector:
    """Approximate func on points xs using nonnegative least squares with given basis functions."""
    m = len(xs)
    n = len(basis_funcs)
    A: Matrix = [[bf(x) for bf in basis_funcs] for x in xs]
    b: Vector = [func(x) for x in xs]
    coeffs = nnls(A, b)
    return coeffs

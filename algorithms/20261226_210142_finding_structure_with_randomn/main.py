"""
main.py
Unit‑test suite and simple demonstration for the randomized low‑rank approximation.
"""

import unittest
import time
from typing import List
from core import (
    generate_random_matrix,
    mat_mul,
    mat_transpose,
    frobenius_norm,
    approximate_matrix,
)

Matrix = List[List[float]]


def identity_matrix(n: int) -> Matrix:
    """Create an n×n identity matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def low_rank_matrix(m: int, n: int, rank: int, seed: int = 42) -> Matrix:
    """
    Construct a deterministic rank‑`rank` matrix A = U * Σ * Vᵀ
    where U and V have orthonormal columns.
    """
    # Simple construction: take first `rank` columns of an identity matrix for U and V
    U = [[1.0 if i == j else 0.0 for j in range(rank)] for i in range(m)]
    V = [[1.0 if i == j else 0.0 for j in range(rank)] for i in range(n)]
    # Singular values decreasing linearly
    sigma = [float(rank - i) for i in range(rank)]
    # Compute Σ * Vᵀ
    SigmaVt = [[sigma[i] * V[j][i] for j in range(n)] for i in range(rank)]
    # Finally A = U * (Σ * Vᵀ)
    A = mat_mul(U, SigmaVt)
    return A


class TestRandomizedApproximation(unittest.TestCase):
    def test_identity_exactness(self):
        """Approximating an identity matrix with full rank should be exact."""
        n = 6
        I = identity_matrix(n)
        A_approx = approximate_matrix(I, rank=n, oversample=0, n_iter=0, seed=1)
        err = frobenius_norm(mat_mul(I, [[1.0]]))  # dummy to silence unused warning
        diff = frobenius_norm([[I[i][j] - A_approx[i][j] for j in range(n)] for i in range(n)])
        self.assertAlmostEqual(diff, 0.0, places=12)

    def test_low_rank_exactness(self):
        """A matrix that is already rank‑k should be recovered (up to numerical noise)."""
        m, n, k = 8, 5, 3
        A = low_rank_matrix(m, n, k)
        A_approx = approximate_matrix(A, rank=k, oversample=2, n_iter=2, seed=123)
        diff = frobenius_norm([[A[i][j] - A_approx[i][j] for j in range(n)] for i in range(m)])
        # Error should be near machine precision (here ~1e-12 due to pure Python arithmetic)
        self.assertLess(diff, 1e-10)

    def test_random_matrix_approximation(self):
        """For a generic matrix, the error should decrease as rank increases."""
        m, n = 30, 25
        A = generate_random_matrix(m, n, seed=2021)
        full_err = frobenius_norm(A)  # error of zero‑rank approximation
        err_r5 = frobenius_norm([[A[i][j] - approximate_matrix(A, rank=5, seed=7)[i][j]
                                 for j in range(n)] for i in range(m)])
        err_r15 = frobenius_norm([[A[i][j] - approximate_matrix(A, rank=15, seed=7)[i][j]
                                  for j in range(n)] for i in range(m)])
        self.assertLess(err_r5, full_err)
        self.assertLess(err_r15, err_r5)

    def test_determinism(self):
        """Same seed must produce identical approximations."""
        m, n = 12, 10
        A = generate_random_matrix(m, n, seed=555)
        approx1 = approximate_matrix(A, rank=4, seed=999)
        approx2 = approximate_matrix(A, rank=4, seed=999)
        diff = frobenius_norm([[approx1[i][j] - approx2[i][j] for j in range(n)] for i in range(m)])
        self.assertAlmostEqual(diff, 0.0, places=12)

    def test_performance_small(self):
        """A quick sanity benchmark (should run under 0.5 s)."""
        m, n = 200, 150
        A = generate_random_matrix(m, n, seed=0)
        start = time.time()
        _ = approximate_matrix(A, rank=20, oversample=5, n_iter=2, seed=0)
        elapsed = time.time() - start
        self.assertLess(elapsed, 0.5)


if __name__ == '__main__':
    # Simple demonstration when the module is executed directly.
    print("Running a quick demo of randomized low‑rank approximation...")
    A_demo = generate_random_matrix(8, 6, seed=42)
    rank_target = 3
    A_approx = approximate_matrix(A_demo, rank=rank_target, seed=1)

    err = frobenius_norm([[A_demo[i][j] - A_approx[i][j] for j in range(6)] for i in range(8)])
    print(f"Target rank: {rank_target}, Frobenius error of approximation: {err:.6e}")

    # Run unit tests
    unittest.main(argv=['first-arg-is-ignored'], exit=False)

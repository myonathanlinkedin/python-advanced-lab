import unittest
import random
import time
from typing import List
from core import (
    mat_mul,
    mat_transpose,
    frobenius_norm,
    random_projection_approx,
    qr_decompose,
    Matrix,
)


def _orthonormal_matrix(rows: int, cols: int) -> Matrix:
    """Generate a random orthonormal matrix via QR of a Gaussian matrix."""
    G = [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
    Q, _ = qr_decompose(G)
    return Q


def _low_rank_matrix(m: int, n: int, r: int) -> Matrix:
    """Construct A = U Σ Vᵀ with rank r."""
    U = _orthonormal_matrix(m, r)
    V = _orthonormal_matrix(n, r)
    # Singular values decreasing geometrically
    sigma = [10.0 / (i + 1) for i in range(r)]
    # Form Σ Vᵀ
    SVt = [[sigma[i] * V[j][i] for j in range(n)] for i in range(r)]
    # Compute A = U * (Σ Vᵀ)
    A = mat_mul(U, SVt)
    return A


class TestRandomProjection(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(0)

    def test_approximation_exact_rank(self) -> None:
        m, n, r = 30, 25, 5
        A = _low_rank_matrix(m, n, r)
        A_hat = random_projection_approx(A, rank=r, oversample=2, n_iter=2)
        err = frobenius_norm(mat_subtract(A, A_hat))
        self.assertLess(err, 1e-6, "Exact‑rank matrix should be recovered")

    def test_error_decreases_with_rank(self) -> None:
        m, n, true_r = 40, 35, 8
        A = _low_rank_matrix(m, n, true_r)
        err_full = frobenius_norm(A)  # baseline
        for k in range(1, true_r + 1):
            A_hat = random_projection_approx(A, rank=k, oversample=3, n_iter=1)
            err = frobenius_norm(mat_subtract(A, A_hat))
            self.assertLessEqual(err, err_full)
            err_full = err  # monotonic decrease expected

    def test_edge_cases(self) -> None:
        # Empty matrix
        self.assertEqual(random_projection_approx([], 0), [])
        # Rank zero
        A = [[1.0, 2.0], [3.0, 4.0]]
        A_hat = random_projection_approx(A, rank=0, oversample=0, n_iter=0)
        self.assertTrue(all(all(abs(x) < 1e-12 for x in row) for row in A_hat))

    def test_invalid_parameters(self) -> None:
        A = [[1.0]]
        with self.assertRaises(ValueError):
            random_projection_approx(A, rank=-1)

    def test_performance_small(self) -> None:
        m, n, r = 200, 180, 20
        A = _low_rank_matrix(m, n, r)
        start = time.time()
        _ = random_projection_approx(A, rank=r, oversample=5, n_iter=2)
        duration = time.time() - start
        self.assertLess(duration, 2.0, "Computation should finish quickly for modest size")


def mat_subtract(A: Matrix, B: Matrix) -> Matrix:
    """Utility for tests – same as core version but re‑implemented to avoid import cycle."""
    if len(A) != len(B) or any(len(r1) != len(r2) for r1, r2 in zip(A, B)):
        raise ValueError("Dimension mismatch")
    return [[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


if __name__ == "__main__":
    unittest.main()

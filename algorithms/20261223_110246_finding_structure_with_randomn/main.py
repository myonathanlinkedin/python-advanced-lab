import unittest
import random
from typing import List

# Import from core
from core import (
    approximate_matrix,
    frobenius_norm,
    random_gaussian_matrix,
    mat_mul,
    transpose,
    Matrix,
)


def identity_matrix(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def zero_matrix(m: int, n: int) -> Matrix:
    return [[0.0 for _ in range(n)] for _ in range(m)]


def rank_one_matrix(u: List[float], v: List[float]) -> Matrix:
    """Outer product u·vᵀ."""
    return [[ui * vj for vj in v] for ui in u]


class TestRandomizedApproximation(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(0)  # deterministic for reproducibility

    def test_identity_approximation(self):
        """Identity matrix should be reconstructed well when rank >= n."""
        n = 5
        I = identity_matrix(n)
        A_approx = approximate_matrix(I, rank=n, oversample=0, seed=42)
        err = frobenius_norm(mat_mul(I, [[1.0]]))  # norm of I (just to use function)
        recon_err = frobenius_norm([[I[i][j] - A_approx[i][j] for j in range(n)] for i in range(n)])
        self.assertLessEqual(recon_err, 1e-10)

    def test_exact_low_rank_matrix(self):
        """If A already has rank ≤ k, the approximation should be exact."""
        m, n, k = 6, 4, 3
        # Build a rank‑k matrix as sum of k rank‑1 terms
        A = zero_matrix(m, n)
        for _ in range(k):
            u = [random.gauss(0, 1) for _ in range(m)]
            v = [random.gauss(0, 1) for _ in range(n)]
            term = rank_one_matrix(u, v)
            A = [[A[i][j] + term[i][j] for j in range(n)] for i in range(m)]
        A_approx = approximate_matrix(A, rank=k, oversample=2, seed=123)
        diff = [[A[i][j] - A_approx[i][j] for j in range(n)] for i in range(m)]
        recon_err = frobenius_norm(diff)
        self.assertLessEqual(recon_err, 1e-9)

    def test_error_decreases_with_rank(self):
        """Increasing the target rank should not increase the approximation error."""
        m, n = 8, 7
        A = random_gaussian_matrix(m, n, seed=7)
        err_rank_2 = frobenius_norm([[A[i][j] - approximate_matrix(A, rank=2, oversample=3, seed=1)[i][j]
                                      for j in range(n)] for i in range(m)])
        err_rank_5 = frobenius_norm([[A[i][j] - approximate_matrix(A, rank=5, oversample=3, seed=1)[i][j]
                                      for j in range(n)] for i in range(m)])
        self.assertLessEqual(err_rank_5, err_rank_2 + 1e-12)

    def test_dimensions_preserved(self):
        """Output matrix must have same dimensions as input."""
        m, n = 10, 3
        A = random_gaussian_matrix(m, n, seed=99)
        A_approx = approximate_matrix(A, rank=2, oversample=4, seed=55)
        self.assertEqual(len(A_approx), m)
        self.assertEqual(len(A_approx[0]), n)

    def test_invalid_input(self):
        """Empty matrix should raise ValueError."""
        with self.assertRaises(ValueError):
            approximate_matrix([], rank=1)


if __name__ == '__main__':
    unittest.main()

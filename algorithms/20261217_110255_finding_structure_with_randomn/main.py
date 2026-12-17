import unittest
import math
from typing import List

from core import mat_mul, approx_matmul, frobenius_norm, Matrix


def _random_matrix(m: int, n: int, seed: int | None = None) -> Matrix:
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(m)]


class TestApproxMatMul(unittest.TestCase):
    def test_exactness_with_full_sampling(self):
        """When s equals the number of columns and each column is sampled once,
        the approximation equals the exact product (up to floating‑point noise)."""
        A = [[1.0, 2.0], [3.0, 4.0]]
        B = [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]]
        # Force uniform probabilities by making all column/row norms equal
        # Use s = n and a deterministic seed that yields each index once.
        exact = mat_mul(A, B)
        approx = approx_matmul(A, B, s=2, seed=0)  # n=2
        for i in range(len(exact)):
            for j in range(len(exact[0])):
                self.assertAlmostEqual(exact[i][j], approx[i][j], places=7)

    def test_zero_matrices(self):
        A = [[0.0, 0.0], [0.0, 0.0]]
        B = [[0.0, 0.0], [0.0, 0.0]]
        approx = approx_matmul(A, B, s=5, seed=42)
        self.assertTrue(all(all(abs(v) < 1e-12 for v in row) for row in approx))

    def test_error_decreases_with_samples(self):
        rng_seed = 12345
        A = _random_matrix(30, 40, seed=rng_seed)
        B = _random_matrix(40, 25, seed=rng_seed + 1)
        exact = mat_mul(A, B)
        norm_exact = frobenius_norm(exact)

        for s in (10, 40, 200):
            approx = approx_matmul(A, B, s=s, seed=0)
            err = frobenius_norm([[approx[i][j] - exact[i][j] for j in range(len(exact[0]))]
                                  for i in range(len(exact))])
            rel_err = err / (norm_exact + 1e-12)
            # Expect relative error to shrink as s grows; allow generous thresholds
            if s == 10:
                self.assertLess(rel_err, 1.0)   # very rough bound
            elif s == 40:
                self.assertLess(rel_err, 0.7)
            else:  # s == 200
                self.assertLess(rel_err, 0.3)

    def test_invalid_dimensions(self):
        A = [[1, 2, 3], [4, 5, 6]]
        B = [[7, 8], [9, 10]]  # inner dimension mismatch (3 vs 2)
        with self.assertRaises(ValueError):
            approx_matmul(A, B, s=5)

    def test_invalid_sample_count(self):
        A = [[1.0]]
        B = [[2.0]]
        with self.assertRaises(ValueError):
            approx_matmul(A, B, s=0)


def demo():
    """Simple demonstration printed when the module is executed directly."""
    A = [[1.0, 0.0, 2.0],
         [0.0, 3.0, 0.0]]
    B = [[4.0, 5.0],
         [6.0, 7.0],
         [8.0, 9.0]]
    exact = mat_mul(A, B)
    approx = approx_matmul(A, B, s=5, seed=42)
    err = frobenius_norm([[approx[i][j] - exact[i][j] for j in range(len(exact[0]))]
                          for i in range(len(exact))])
    print("Exact product:")
    for row in exact:
        print(row)
    print("\nApproximate product (s=5):")
    for row in approx:
        print(row)
    print(f"\nFrobenius norm of error: {err:.6f}")


if __name__ == '__main__':
    # Run unit tests
    unittest.main(argv=['first-arg-is-ignored'], exit=False)

    # Run demo
    print("\n--- Demo ---")
    demo()

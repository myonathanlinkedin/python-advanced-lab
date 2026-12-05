import unittest
from typing import List
from core import conjugate_gradient, diagonal_preconditioner, Matrix, Vector

def gaussian_elimination(A: Matrix, b: Vector) -> Vector:
    """Simple dense Gaussian elimination with partial pivoting for testing."""
    n = len(A)
    # Build augmented matrix
    M = [row[:] + [b_i] for row, b_i in zip(A, b)]

    # Forward elimination
    for i in range(n):
        # Pivot
        max_row = max(range(i, n), key=lambda r: abs(M[r][i]))
        if M[max_row][i] == 0:
            raise ValueError("Matrix is singular.")
        M[i], M[max_row] = M[max_row], M[i]

        pivot = M[i][i]
        for j in range(i, n + 1):
            M[i][j] /= pivot

        for k in range(i + 1, n):
            factor = M[k][i]
            for j in range(i, n + 1):
                M[k][j] -= factor * M[i][j]

    # Back substitution
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
    return x

class TestPCG(unittest.TestCase):
    def setUp(self) -> None:
        # SPD matrix (3x3)
        self.A: Matrix = [
            [4.0, 1.0, 0.0],
            [1.0, 3.0, 1.0],
            [0.0, 1.0, 2.0],
        ]
        self.b: Vector = [1.0, 2.0, 0.0]
        self.x_true = gaussian_elimination(self.A, self.b)

    def test_basic_pcg(self) -> None:
        x, info = conjugate_gradient(self.A, self.b, tol=1e-10)
        for xi, xt in zip(x, self.x_true):
            self.assertAlmostEqual(xi, xt, places=8)
        self.assertLessEqual(info["iterations"], len(self.b))

    def test_pcg_with_diagonal_preconditioner(self) -> None:
        # Diagonal of A as preconditioner
        diag = [row[i] for i, row in enumerate(self.A)]
        M = diagonal_preconditioner(diag)
        x, info = conjugate_gradient(self.A, self.b, M=M, tol=1e-10)
        for xi, xt in zip(x, self.x_true):
            self.assertAlmostEqual(xi, xt, places=8)
        # Preconditioning should not increase iterations
        self.assertLessEqual(info["iterations"], len(self.b))

    def test_accelerated_pcg(self) -> None:
        x_std, info_std = conjugate_gradient(self.A, self.b, tol=1e-8, accel=False)
        x_acc, info_acc = conjugate_gradient(self.A, self.b, tol=1e-8, accel=True)
        # Both should be close to true solution
        for xi, xt in zip(x_std, self.x_true):
            self.assertAlmostEqual(xi, xt, places=6)
        for xi, xt in zip(x_acc, self.x_true):
            self.assertAlmostEqual(xi, xt, places=6)
        # Acceleration should not require more iterations than the plain version
        self.assertLessEqual(info_acc["iterations"], info_std["iterations"])

    def test_zero_rhs(self) -> None:
        b_zero: Vector = [0.0, 0.0, 0.0]
        x, info = conjugate_gradient(self.A, b_zero, tol=1e-12)
        self.assertTrue(all(abs(xi) < 1e-12 for xi in x))
        self.assertEqual(info["iterations"], 0)

    def test_invalid_matrix(self) -> None:
        # Non‑SPD matrix should still run but may not converge; we check that it raises no exception
        A_bad: Matrix = [
            [0.0, 1.0],
            [1.0, 0.0],
        ]
        b_bad: Vector = [1.0, 1.0]
        x, info = conjugate_gradient(A_bad, b_bad, max_iter=5)
        self.assertEqual(len(x), 2)  # just ensure shape matches

if __name__ == "__main__":
    unittest.main()

import unittest
from typing import List
from core import factorize, random_matrix, compute_laplacian, frobenius_norm, zeros, transpose, mat_mul

Matrix = List[List[float]]


def generate_symmetric_adjacency(n: int, prob: float = 0.3) -> Matrix:
    """Simple random undirected graph adjacency matrix."""
    A = zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            if random.random() < prob:
                w = random.random()
                A[i][j] = A[j][i] = w
    return A


class TestGraphRegularizedSparseNMF(unittest.TestCase):
    def test_factor_shapes(self):
        m, n, k = 6, 5, 3
        X = random_matrix(m, n, 0.0, 5.0)
        A = generate_symmetric_adjacency(n, 0.4)
        U, V = factorize(X, k, alpha=0.1, beta=0.1, adjacency=A, max_iter=100, lr=0.005)
        self.assertEqual(len(U), m)
        self.assertEqual(len(U[0]), k)
        self.assertEqual(len(V), k)
        self.assertEqual(len(V[0]), n)

    def test_nonnegativity_U(self):
        m, n, k = 4, 4, 2
        X = random_matrix(m, n, -2.0, 2.0)
        A = generate_symmetric_adjacency(n, 0.5)
        U, _ = factorize(X, k, alpha=0.2, beta=0.5, adjacency=A, max_iter=150, lr=0.01)
        for row in U:
            for val in row:
                self.assertGreaterEqual(val, 0.0)

    def test_error_decreases(self):
        m, n, k = 5, 5, 2
        X = random_matrix(m, n, 0.0, 3.0)
        A = generate_symmetric_adjacency(n, 0.3)
        # Run two phases: first few iterations, then more
        U1, V1 = factorize(X, k, alpha=0.05, beta=0.05, adjacency=A, max_iter=20, lr=0.01)
        err1 = frobenius_norm(mat_sub(X, mat_mul(U1, V1))) ** 2
        U2, V2 = factorize(X, k, alpha=0.05, beta=0.05, adjacency=A, max_iter=200, lr=0.01)
        err2 = frobenius_norm(mat_sub(X, mat_mul(U2, V2))) ** 2
        self.assertLessEqual(err2, err1 + 1e-6)  # allow tiny numerical wiggle

    def test_laplacian_properties(self):
        n = 4
        A = generate_symmetric_adjacency(n, 0.6)
        L = compute_laplacian(A)
        # L should be symmetric and rows sum to zero
        for i in range(n):
            row_sum = sum(L[i])
            self.assertAlmostEqual(row_sum, 0.0, places=7)
            for j in range(n):
                self.assertAlmostEqual(L[i][j], L[j][i], places=7)


if __name__ == '__main__':
    unittest.main()

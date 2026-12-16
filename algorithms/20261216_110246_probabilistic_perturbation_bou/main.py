import unittest
import math
from core import (
    mat_mul,
    mat_transpose,
    mat_norm_frobenius,
    mat_norm_2,
    random_gaussian_matrix,
    randomized_svd,
    perturbation_bound,
    mat_identity,
    mat_zero,
)

class TestMatrixUtilities(unittest.TestCase):
    def test_mat_mul_identity(self):
        I = mat_identity(4)
        A = [[i + j for j in range(4)] for i in range(4)]
        AI = mat_mul(A, I)
        IA = mat_mul(I, A)
        self.assertEqual(AI, A)
        self.assertEqual(IA, A)

    def test_mat_transpose(self):
        A = [[1, 2, 3], [4, 5, 6]]
        AT = mat_transpose(A)
        self.assertEqual(AT, [[1, 4], [2, 5], [3, 6]])

    def test_norms(self):
        A = [[3, 4], [0, 0]]
        self.assertAlmostEqual(mat_norm_frobenius(A), 5.0)
        self.assertAlmostEqual(mat_norm_2(A), 5.0, places=5)

    def test_random_gaussian_matrix_stats(self):
        m, n = 100, 80
        G = random_gaussian_matrix(m, n)
        flat = [x for row in G for x in row]
        mean = sum(flat) / (m * n)
        var = sum((x - mean) ** 2 for x in flat) / (m * n)
        self.assertAlmostEqual(mean, 0.0, delta=0.1)
        self.assertAlmostEqual(var, 1.0, delta=0.2)

class TestRandomizedSVD(unittest.TestCase):
    def test_diagonal_matrix(self):
        # Construct a diagonal matrix with known singular values
        diag_vals = [10.0, 5.0, 2.0, 1.0]
        n = len(diag_vals)
        A = [[diag_vals[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        k = 3
        U, S, Vt = randomized_svd(A, k, p=2, q=1)
        # Singular values should be close to the top k diagonal entries
        for approx, exact in zip(S, sorted(diag_vals, reverse=True)[:k]):
            self.assertAlmostEqual(approx, exact, delta=0.5)

    def test_approximation_error(self):
        # Low‑rank matrix plus small noise
        m, n, rank = 30, 25, 5
        # Generate low‑rank factorization
        random = random_gaussian_matrix
        X = random(m, rank)
        Y = random(rank, n)
        A = mat_mul(X, Y)  # rank ≤ rank
        # Add Gaussian noise
        noise = random_gaussian_matrix(m, n, std=0.01)
        A_noisy = [[A[i][j] + noise[i][j] for j in range(n)] for i in range(m)]
        k = rank
        U, S, Vt = randomized_svd(A_noisy, k, p=5, q=2)
        # Reconstruct approximation
        Sigma = [[S[i] if i == j else 0.0 for j in range(k)] for i in range(k)]
        US = mat_mul(U, Sigma)          # m x k
        A_approx = mat_mul(US, Vt)      # m x n
        # Frobenius error should be comparable to noise level
        err = mat_norm_frobenius([[A_noisy[i][j] - A_approx[i][j] for j in range(n)] for i in range(m)])
        noise_norm = mat_norm_frobenius(noise)
        self.assertLessEqual(err, 2 * noise_norm)

class TestPerturbationBound(unittest.TestCase):
    def test_zero_matrix(self):
        Z = mat_zero(5, 5)
        b = perturbation_bound(Z, delta=0.01)
        self.assertEqual(b, 0.0)

    def test_monotonic_delta(self):
        E = random_gaussian_matrix(8, 6, std=0.5)
        b1 = perturbation_bound(E, delta=0.1)
        b2 = perturbation_bound(E, delta=0.01)
        self.assertLess(b1, b2)  # tighter confidence → larger bound

    def test_consistency_with_norm(self):
        E = random_gaussian_matrix(10, 10, std=0.3)
        bound = perturbation_bound(E, delta=0.05)
        # Deterministic spectral norm is a valid upper bound with high probability
        actual = mat_norm_2(E)
        self.assertLessEqual(actual, bound * 1.5)  # allow slack due to inequality looseness

if __name__ == '__main__':
    unittest.main()

import math
import random
import sys
from typing import List

# Import from core
from core import (
    mat_norm_frobenius,
    randomized_svd,
    reconstruct_from_svd,
)

Matrix = List[List[float]]


def generate_test_matrix(m: int, n: int, rank: int) -> Matrix:
    """Generate an m×n matrix of exact rank `rank`."""
    if rank > min(m, n):
        raise ValueError("rank must be <= min(m,n)")
    # random low‑rank factors
    A = [[random.random() for _ in range(rank)] for _ in range(m)]
    B = [[random.random() for _ in range(n)] for _ in range(rank)]
    # Multiply A (m×rank) by B (rank×n)
    return [[sum(A[i][k] * B[k][j] for k in range(rank)) for j in range(n)] for i in range(m)]


def test_randomized_svd_basic():
    random.seed(0)
    m, n, true_rank = 30, 25, 5
    A = generate_test_matrix(m, n, true_rank)

    # Request rank equal to true rank
    k = true_rank
    U, S, Vt = randomized_svd(A, k, p=5, q=2)

    # Verify dimensions
    assert len(U) == m and len(U[0]) == k, "U shape mismatch"
    assert len(S) == k, "Singular values length mismatch"
    assert len(Vt) == k and len(Vt[0]) == n, "Vt shape mismatch"

    # Reconstruction error should be near machine precision for exact low‑rank matrix
    A_hat = reconstruct_from_svd(U, S, Vt)
    err = mat_norm_frobenius([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    rel_err = err / (mat_norm_frobenius(A) + 1e-12)
    assert rel_err < 1e-8, f"Relative reconstruction error too high: {rel_err}"


def test_randomized_svd_overapprox():
    random.seed(1)
    m, n, true_rank = 40, 35, 8
    A = generate_test_matrix(m, n, true_rank)

    # Ask for a higher rank than true rank
    k = 12
    U, S, Vt = randomized_svd(A, k, p=5, q=1)

    # The smallest singular values should be near zero
    for i in range(true_rank, k):
        assert abs(S[i]) < 1e-6, f"Expected near‑zero singular value at index {i}, got {S[i]}"

    # Reconstruction error should still be tiny
    A_hat = reconstruct_from_svd(U, S, Vt)
    err = mat_norm_frobenius([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    rel_err = err / (mat_norm_frobenius(A) + 1e-12)
    assert rel_err < 1e-7, f"Relative error too high: {rel_err}"


def test_invalid_parameters():
    A = [[1.0, 2.0], [3.0, 4.0]]
    try:
        randomized_svd(A, 0)
        assert False, "Expected ValueError for non‑positive rank"
    except ValueError:
        pass
    try:
        randomized_svd(A, 5)
        assert False, "Expected ValueError for rank > min(m,n)"
    except ValueError:
        pass


def run_all_tests():
    test_randomized_svd_basic()
    test_randomized_svd_overapprox()
    test_invalid_parameters()
    print("All tests passed.")


if __name__ == "__main__":
    # Simple demo: approximate a random matrix and report error
    random.seed(42)
    m, n, k = 50, 40, 10
    A = [[random.random() for _ in range(n)] for _ in range(m)]
    U, S, Vt = randomized_svd(A, k, p=5, q=2)
    A_hat = reconstruct_from_svd(U, S, Vt)
    err = mat_norm_frobenius([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    rel_err = err / (mat_norm_frobenius(A) + 1e-12)
    print(f"Approximation rank {k}: relative Frobenius error = {rel_err:.2e}")

    # Run unit tests
    run_all_tests()

from __future__ import annotations
import random
import math
from typing import List
from .types import Matrix
from .engine import (
    randomized_low_rank_approx,
    frobenius_norm,
    rank,
    transpose,
    mat_mul,
    _zeros,
)

def _random_dense_matrix(m: int, n: int, seed: int | None = None) -> Matrix:
    rng = random.Random(seed)
    return [[rng.uniform(-10.0, 10.0) for _ in range(n)] for _ in range(m)]

def _identity_matrix(n: int) -> Matrix:
    I = _zeros(n, n)
    for i in range(n):
        I[i][i] = 1.0
    return I

def _assert_approx_equal(a: float, b: float, tol: float = 1e-6) -> None:
    assert abs(a - b) <= tol, f"Values {a} and {b} differ by more than {tol}"

def _test_random_low_rank() -> None:
    m, n = 60, 40
    A = _random_dense_matrix(m, n, seed=42)
    k = 10
    A_hat = randomized_low_rank_approx(A, k, p=5, q=2)

    # Dimensions must match
    assert len(A_hat) == m and len(A_hat[0]) == n, "Approximation size mismatch"

    # Rank must be ≤ k + p
    max_rank = k + 5
    r = rank(A_hat)
    assert r <= max_rank, f"Rank {r} exceeds allowed {max_rank}"

    # Approximation error must be less than original Frobenius norm
    err = frobenius_norm([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    orig_norm = frobenius_norm(A)
    assert err <= orig_norm, "Approximation error larger than original norm"

    # For a zero matrix, approximation should be zero
    Z = _zeros(m, n)
    Z_hat = randomized_low_rank_approx(Z, k)
    assert all(all(abs(val) < 1e-12 for val in row) for row in Z_hat), "Zero matrix not preserved"

def _test_edge_cases() -> None:
    # k = 0 should return zero matrix
    A = _random_dense_matrix(5, 7, seed=1)
    Z = randomized_low_rank_approx(A, 0)
    assert all(all(abs(v) < 1e-12 for v in row) for row in Z), "k=0 did not produce zero matrix"

    # k equal to min dimension should reproduce A (up to numerical error)
    m, n = 8, 6
    A = _random_dense_matrix(m, n, seed=3)
    A_hat = randomized_low_rank_approx(A, min(m, n), p=0, q=0)
    diff_norm = frobenius_norm([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    _assert_approx_equal(diff_norm, 0.0, tol=1e-6)

    # Invalid k should raise
    try:
        randomized_low_rank_approx(A, -1)
        assert False, "Negative k did not raise"
    except ValueError:
        pass

    try:
        randomized_low_rank_approx(A, max(m, n) + 1)
        assert False, "Too large k did not raise"
    except ValueError:
        pass

def _demo() -> None:
    print("Demo: Randomized low‑rank approximation")
    m, n = 30, 20
    A = _random_dense_matrix(m, n, seed=2023)
    k = 5
    A_hat = randomized_low_rank_approx(A, k)
    err = frobenius_norm([[A[i][j] - A_hat[i][j] for j in range(n)] for i in range(m)])
    print(f"Original Frobenius norm: {frobenius_norm(A):.4f}")
    print(f"Approximation error (rank ≤ {k+5}): {err:.4f}")
    print(f"Approximation rank: {rank(A_hat)}")

if __name__ == '__main__':
    _test_random_low_rank()
    _test_edge_cases()
    _demo()
    print("All tests passed.")

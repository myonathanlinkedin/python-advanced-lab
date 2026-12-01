import math
import random
from typing import List

from core import (
    generate_low_rank,
    mask_matrix,
    apply_mask,
    svt_completion,
    frobenius_norm,
    zeros,
)

def matrices_close(A: List[List[float]], B: List[List[float]], eps: float = 1e-3) -> bool:
    return frobenius_norm([[a - b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]) < eps

def test_exact_completion():
    random.seed(0)
    m, n, r = 6, 5, 2
    M = generate_low_rank(m, n, r)
    mask = mask_matrix(m, n, observed_fraction=0.6)
    Y = apply_mask(M, mask)
    X_hat = svt_completion(Y, mask, tau=2.5, max_iter=300, tol=1e-5)
    assert matrices_close(M, X_hat, eps=1e-2), "Recovered matrix deviates beyond tolerance"

def test_full_observation():
    random.seed(1)
    m, n, r = 4, 4, 1
    M = generate_low_rank(m, n, r)
    mask = [[True]*n for _ in range(m)]
    Y = apply_mask(M, mask)
    X_hat = svt_completion(Y, mask, tau=0.5, max_iter=100, tol=1e-6)
    assert matrices_close(M, X_hat, eps=1e-6), "Full observation should return original matrix"

def test_no_observation():
    random.seed(2)
    m, n, r = 3, 3, 1
    M = generate_low_rank(m, n, r)
    mask = [[False]*n for _ in range(m)]
    Y = apply_mask(M, mask)
    X_hat = svt_completion(Y, mask, tau=1.0, max_iter=10, tol=1e-6)
    # With no data, algorithm should return zero matrix (initial iterate)
    assert matrices_close(X_hat, zeros(m, n), eps=1e-9), "No observations should yield zero matrix"

def run_all_tests():
    test_exact_completion()
    test_full_observation()
    test_no_observation()
    print("All tests passed.")

if __name__ == "__main__":
    run_all_tests()

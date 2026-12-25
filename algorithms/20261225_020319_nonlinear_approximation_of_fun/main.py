from __future__ import annotations
from typing import List, Callable
import math
import sys

# Import from local modules
from custom_types import Matrix, Vector, BasisFunction
from engine import nnls, approximate_function

def test_nnls_simple() -> None:
    A: Matrix = [[1.0, 1.0], [1.0, -1.0]]
    b: Vector = [1.0, 0.0]
    x = nnls(A, b)
    assert abs(x[0] - 0.5) < 1e-6, f"Expected 0.5, got {x[0]}"
    assert abs(x[1] - 0.5) < 1e-6, f"Expected 0.5, got {x[1]}"

def test_nnls_nonnegativity() -> None:
    A: Matrix = [[1.0, 2.0], [3.0, 4.0]]
    b: Vector = [1.0, 1.0]
    x = nnls(A, b)
    assert x[0] >= -1e-8, f"x[0] negative: {x[0]}"
    assert x[1] >= -1e-8, f"x[1] negative: {x[1]}"
    # Expected solution approximately [0, 0.3]
    assert abs(x[0] - 0.0) < 1e-6, f"Expected 0, got {x[0]}"
    assert abs(x[1] - 0.3) < 1e-6, f"Expected 0.3, got {x[1]}"

def test_approximation_polynomial() -> None:
    # Approximate f(x) = x^2 on [0,1] with polynomial basis up to degree 2
    func = lambda x: x * x
    basis: List[Callable[[float], float]] = [lambda x: 1.0,
                                             lambda x: x,
                                             lambda x: x * x]
    xs = [i / 10.0 for i in range(11)]
    coeffs = approximate_function(func, basis, xs)
    # Expected coefficients close to [0, 0, 1]
    assert abs(coeffs[0]) < 1e-2, f"Constant term not near 0: {coeffs[0]}"
    assert abs(coeffs[1]) < 1e-2, f"Linear term not near 0: {coeffs[1]}"
    assert abs(coeffs[2] - 1.0) < 1e-2, f"Quadratic term not near 1: {coeffs[2]}"

def demo() -> None:
    # Approximate sin(x) on [0, pi] with polynomial basis up to degree 5
    func = math.sin
    basis: List[Callable[[float], float]] = [lambda x: 1.0,
                                             lambda x: x,
                                             lambda x: x * x,
                                             lambda x: x * x * x,
                                             lambda x: x * x * x * x,
                                             lambda x: x * x * x * x * x]
    xs = [i * math.pi / 20.0 for i in range(21)]
    coeffs = approximate_function(func, basis, xs)
    print("Coefficients for sin(x) approximation (degree 5):")
    for i, c in enumerate(coeffs):
        print(f"  a{i} = {c:.6f}")
    # Compute max error
    max_err = max(abs(func(x) - sum(coeffs[j] * basis[j](x) for j in range(len(coeffs))) )
                  for x in xs)
    print(f"Maximum error on sample points: {max_err:.6e}")

if __name__ == "__main__":
    test_nnls_simple()
    test_nnls_nonnegativity()
    test_approximation_polynomial()
    demo()
    print("All tests passed successfully.")

"""
main.py
Unit‑test suite and demonstration for the fast matrix multiplication implementation.
"""

import random
import unittest
from typing import List

from core import multiply

Matrix = List[List[int]]


def _naive(A: Matrix, B: Matrix) -> Matrix:
    """Reference naive multiplication for verification."""
    n, m, p = len(A), len(B[0]), len(A[0])
    result = [[0] * m for _ in range(n)]
    for i in range(n):
        for k in range(p):
            aik = A[i][k]
            if aik == 0:
                continue
            for j in range(m):
                result[i][j] += aik * B[k][j]
    return result


class TestFastMatrixMultiplication(unittest.TestCase):
    def _random_matrix(self, rows: int, cols: int, low: int = -10, high: int = 10) -> Matrix:
        return [[random.randint(low, high) for _ in range(cols)] for _ in range(rows)]

    def test_small_square(self):
        for size in range(1, 9):
            A = self._random_matrix(size, size)
            B = self._random_matrix(size, size)
            expected = _naive(A, B)
            result = multiply(A, B)
            self.assertEqual(result, expected, f"Failed on size {size}")

    def test_rectangular(self):
        dimensions = [(2, 3, 4), (5, 2, 3), (7, 5, 1), (1, 8, 6)]
        for n, p, m in dimensions:
            A = self._random_matrix(n, p)
            B = self._random_matrix(p, m)
            expected = _naive(A, B)
            result = multiply(A, B)
            self.assertEqual(result, expected,
                             f"Failed on dimensions {n}x{p} * {p}x{m}")

    def test_identity(self):
        for size in [1, 2, 4, 8]:
            I = [[1 if i == j else 0 for j in range(size)] for i in range(size)]
            A = self._random_matrix(size, size)
            self.assertEqual(multiply(I, A), A)
            self.assertEqual(multiply(A, I), A)

    def test_zero_matrix(self):
        for rows, cols, inner in [(3, 4, 5), (6, 2, 2)]:
            A = [[0] * inner for _ in range(rows)]
            B = self._random_matrix(inner, cols)
            expected = [[0] * cols for _ in range(rows)]
            self.assertEqual(multiply(A, B), expected)
            self.assertEqual(multiply(B, A), _naive(B, A))

    def test_large_power_of_two(self):
        size = 64  # 2^6, triggers recursion depth but stays within time limits
        A = self._random_matrix(size, size)
        B = self._random_matrix(size, size)
        expected = _naive(A, B)
        result = multiply(A, B)
        self.assertEqual(result, expected)

    def test_non_power_of_two(self):
        rows, inner, cols = 45, 30, 27
        A = self._random_matrix(rows, inner)
        B = self._random_matrix(inner, cols)
        expected = _naive(A, B)
        result = multiply(A, B)
        self.assertEqual(result, expected)


if __name__ == "__main__":
    # Run unit tests with increased verbosity
    unittest.main(verbosity=2)

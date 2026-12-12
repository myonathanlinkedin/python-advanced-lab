"""
main.py
---------

Unit‑test suite and simple benchmark for the CSRMatrix implementation.
"""

import unittest
import random
import time
from typing import List

from core import CSRMatrix


def _naive_matvec(dense: List[List[float]], x: List[float]) -> List[float]:
    """Reference dense multiplication used for correctness checks."""
    rows = len(dense)
    cols = len(dense[0]) if rows else 0
    if len(x) != cols:
        raise ValueError("dimension mismatch")
    return [sum(dense[r][c] * x[c] for c in range(cols)) for r in range(rows)]


class TestCSRMatrix(unittest.TestCase):
    def test_empty_matrix(self):
        csr = CSRMatrix.from_dense([])
        self.assertEqual(csr.shape, (0, 0))
        self.assertEqual(csr.matvec([]), [])

    def test_single_element(self):
        dense = [[5.0]]
        csr = CSRMatrix.from_dense(dense)
        self.assertEqual(csr.shape, (1, 1))
        self.assertEqual(csr.matvec([2.0]), [10.0])
        self.assertEqual(csr.matvec_parallel([2.0]), [10.0])

    def test_rectangular(self):
        dense = [
            [0, 3, 0, 0],
            [22, 0, 0, 7],
            [0, 0, 0, 0],
            [5, 0, 1, 0],
        ]
        csr = CSRMatrix.from_dense(dense)
        vec = [1, 2, 3, 4]
        expected = _naive_matvec(dense, vec)
        self.assertEqual(csr.matvec(vec), expected)
        self.assertEqual(csr.matvec_parallel(vec), expected)

    def test_random_small(self):
        random.seed(0)
        rows, cols = 10, 12
        density = 0.2
        dense = [
            [float(random.random()) if random.random() < density else 0.0 for _ in range(cols)]
            for _ in range(rows)
        ]
        csr = CSRMatrix.from_dense(dense)
        vec = [random.random() for _ in range(cols)]
        expected = _naive_matvec(dense, vec)
        self.assertEqual(csr.matvec(vec), expected)
        self.assertEqual(csr.matvec_parallel(vec), expected)

    def test_mismatch_dimension(self):
        csr = CSRMatrix.from_dense([[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            csr.matvec([1])  # too short
        with self.assertRaises(ValueError):
            csr.matvec_parallel([1, 2, 3])  # too long

    def test_parallel_correctness_large(self):
        random.seed(1)
        rows, cols = 500, 400
        density = 0.05
        dense = [
            [float(random.random()) if random.random() < density else 0.0 for _ in range(cols)]
            for _ in range(rows)
        ]
        csr = CSRMatrix.from_dense(dense)
        vec = [random.random() for _ in range(cols)]
        expected = _naive_matvec(dense, vec)
        self.assertEqual(csr.matvec_parallel(vec, num_threads=8), expected)

    def test_operator_overload(self):
        dense = [[0, 2], [3, 0]]
        csr = CSRMatrix.from_dense(dense)
        vec = [4, 5]
        self.assertEqual(csr * vec, csr.matvec(vec))
        self.assertEqual(vec * csr, csr.matvec(vec))

    def test_coo_construction(self):
        rows = [0, 0, 1, 2]
        cols = [1, 2, 0, 2]
        vals = [10, 20, 30, 40]
        shape = (3, 4)
        csr = CSRMatrix.from_coo(rows, cols, vals, shape)
        dense = [
            [0, 10, 20, 0],
            [30, 0, 0, 0],
            [0, 0, 40, 0],
        ]
        vec = [1, 2, 3, 4]
        expected = _naive_matvec(dense, vec)
        self.assertEqual(csr.matvec(vec), expected)

    def test_performance_benchmark(self):
        """Simple benchmark to ensure parallel version is not slower than sequential."""
        rows, cols = 2000, 1500
        density = 0.01
        # Build a random sparse matrix
        dense = [
            [float(random.random()) if random.random() < density else 0.0 for _ in range(cols)]
            for _ in range(rows)
        ]
        csr = CSRMatrix.from_dense(dense)
        vec = [random.random() for _ in range(cols)]

        start_seq = time.perf_counter()
        seq_res = csr.matvec(vec)
        t_seq = time.perf_counter() - start_seq

        start_par = time.perf_counter()
        par_res = csr.matvec_parallel(vec, num_threads=8)
        t_par = time.perf_counter() - start_par

        self.assertEqual(seq_res, par_res)
        # On modest hardware parallel may be slightly slower; we only assert it does not explode.
        self.assertLess(t_par, t_seq * 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

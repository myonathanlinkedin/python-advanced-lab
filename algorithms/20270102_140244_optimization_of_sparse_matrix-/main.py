"""
main.py
---------

Unit‑test suite and simple benchmark for the CSRMatrix implementation.
"""

import random
import time
import unittest
from typing import List

from core import CSRMatrix


def _naive_matvec(dense: List[List[float]], x: List[float]) -> List[float]:
    """Reference dense multiplication used for correctness checks."""
    n_rows = len(dense)
    n_cols = len(dense[0]) if n_rows else 0
    if len(x) != n_cols:
        raise ValueError("Dimension mismatch")
    return [sum(dense[i][j] * x[j] for j in range(n_cols)) for i in range(n_rows)]


def _random_sparse_dense(
    n_rows: int, n_cols: int, density: float, seed: int | None = None
) -> List[List[float]]:
    """Generate a random dense matrix with given sparsity."""
    rng = random.Random(seed)
    dense = [[0.0 for _ in range(n_cols)] for _ in range(n_rows)]
    total = n_rows * n_cols
    nnz = int(total * density)
    for _ in range(nnz):
        i = rng.randrange(n_rows)
        j = rng.randrange(n_cols)
        # Overwrite possible duplicates – still respects density bound.
        dense[i][j] = rng.uniform(-10.0, 10.0)
    return dense


class TestCSRMatrix(unittest.TestCase):
    def test_empty_matrix(self):
        dense = []
        csr = CSRMatrix.from_dense(dense)
        self.assertEqual(csr.shape, (0, 0))
        self.assertEqual(csr.matvec([], 1), [])

    def test_single_element(self):
        dense = [[5.0]]
        csr = CSRMatrix.from_dense(dense)
        self.assertEqual(csr.shape, (1, 1))
        self.assertEqual(csr.matvec([2.0]), [10.0])

    def test_row_vector(self):
        dense = [[0, 3, 0, 4]]
        csr = CSRMatrix.from_dense(dense)
        self.assertEqual(csr.shape, (1, 4))
        self.assertEqual(csr.matvec([1, 2, 3, 4]), [3 * 2 + 4 * 4])

    def test_column_vector(self):
        dense = [[0], [7], [0], [0]]
        csr = CSRMatrix.from_dense(dense)
        self.assertEqual(csr.shape, (4, 1))
        self.assertEqual(csr.matvec([5]), [0, 35, 0, 0])

    def test_random_small(self):
        for seed in range(5):
            dense = _random_sparse_dense(8, 6, density=0.2, seed=seed)
            csr = CSRMatrix.from_dense(dense)
            x = [random.uniform(-5, 5) for _ in range(6)]
            expected = _naive_matvec(dense, x)
            result = csr.matvec(x, num_threads=2)
            for a, b in zip(expected, result):
                self.assertAlmostEqual(a, b, places=7)

    def test_dimension_mismatch(self):
        dense = [[1, 0], [0, 1]]
        csr = CSRMatrix.from_dense(dense)
        with self.assertRaises(ValueError):
            csr.matvec([1, 2, 3])  # Too long

    def test_parallel_consistency(self):
        dense = _random_sparse_dense(200, 150, density=0.05, seed=42)
        csr = CSRMatrix.from_dense(dense)
        x = [random.uniform(-1, 1) for _ in range(150)]
        serial = csr.matvec(x, num_threads=1)
        parallel = csr.matvec(x, num_threads=8)
        for a, b in zip(serial, parallel):
            self.assertAlmostEqual(a, b, places=7)

    def test_large_performance(self):
        # This test is not a strict performance benchmark but ensures
        # the implementation completes within a reasonable time.
        dense = _random_sparse_dense(1000, 800, density=0.01, seed=123)
        csr = CSRMatrix.from_dense(dense)
        x = [random.random() for _ in range(800)]

        start = time.perf_counter()
        _ = csr.matvec(x, num_threads=1)
        serial_time = time.perf_counter() - start

        start = time.perf_counter()
        _ = csr.matvec(x, num_threads=4)
        parallel_time = time.perf_counter() - start

        # Parallel should not be dramatically slower than serial.
        self.assertLess(parallel_time, serial_time * 2.0)


if __name__ == "__main__":
    # Run unit tests.
    unittest.main(verbosity=2)
    # Simple demo (executed after tests if the script is run directly).
    demo_dense = [
        [0, 0, 3],
        [4, 0, 0],
        [0, 5, 0],
    ]
    csr_demo = CSRMatrix.from_dense(demo_dense)
    vec = [1, 2, 3]
    print("Demo matrix (dense):", demo_dense)
    print("Vector:", vec)
    print("Result (serial):", csr_demo.matvec(vec, num_threads=1))
    print("Result (parallel, 2 threads):", csr_demo.matvec(vec, num_threads=2))

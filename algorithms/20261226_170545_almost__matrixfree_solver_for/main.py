import unittest
import random
from typing import List
from core import abs_normal_solve, solve_linear_system, identity, mat_mul

Vector = List[float]
Matrix = List[List[float]]


class TestAbsNormalSolver(unittest.TestCase):
    def test_zero_L(self):
        c = [1.0, 2.0]
        Z = [[1.0, 0.0],
             [0.0, 1.0]]
        L = [[0.0, 0.0],
             [0.0, 0.0]]
        x = [3.0, 4.0]
        y = abs_normal_solve(c, Z, L, x)
        self.assertAlmostEqual(y[0], 4.0)
        self.assertAlmostEqual(y[1], 6.0)

    def test_positive_L(self):
        c = [0.0, 0.0]
        Z = [[1.0, 0.0],
             [0.0, 1.0]]
        L = [[0.5, 0.0],
             [0.0, 0.5]]
        x = [2.0, 2.0]
        y = abs_normal_solve(c, Z, L, x)
        self.assertAlmostEqual(y[0], 4.0, places=7)
        self.assertAlmostEqual(y[1], 4.0, places=7)

    def test_sign_flip(self):
        c = [0.0, 0.0]
        Z = [[1.0, 0.0],
             [0.0, 1.0]]
        L = [[0.0, 1.0],
             [1.0, 0.0]]
        x = [1.0, -1.0]
        y = abs_normal_solve(c, Z, L, x)
        self.assertAlmostEqual(y[0], 1.0, places=7)
        self.assertAlmostEqual(y[1], 0.0, places=7)

    def test_singular_matrix_error(self):
        c = [0.0]
        Z = [[0.0]]
        L = [[1.0]]  # I - L*sign(y) becomes singular when sign(y)=1
        x = [0.0]
        with self.assertRaises(RuntimeError):
            abs_normal_solve(c, Z, L, x, max_iter=5)

    def test_random_small(self):
        random.seed(0)
        for _ in range(10):
            n = 2
            m = 2
            c = [random.uniform(-1, 1) for _ in range(m)]
            Z = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(m)]
            L = [[random.uniform(-0.3, 0.3) for _ in range(m)] for _ in range(m)]
            x = [random.uniform(-1, 1) for _ in range(n)]
            y = abs_normal_solve(c, Z, L, x)
            # Verify residual
            a = [ci + sum(Zi[j] * xj for j, xj in enumerate(x)) for ci, Zi in zip(c, Z)]
            lhs = [yi for yi in y]
            rhs = [ai + sum(Li[j] * abs(yj) for j, yj in enumerate(y)) for ai, Li in zip(a, L)]
            for l, r in zip(lhs, rhs):
                self.assertAlmostEqual(l, r, places=6)


if __name__ == "__main__":
    unittest.main()

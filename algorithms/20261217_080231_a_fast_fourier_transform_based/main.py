import math
import random
import unittest
from core import HelmholtzSolver1D

class TestHelmholtzSolver1D(unittest.TestCase):
    def test_single_mode(self):
        """Exact solution for a single sine mode."""
        N = 64
        L = 1.0
        k = 10.0
        m = 3  # mode number
        xs = [i * L / N for i in range(N)]
        f = [math.sin(2.0 * math.pi * m * x / L) for x in xs]

        solver = HelmholtzSolver1D(N, L, k)
        u = solver.solve(f)

        factor = 1.0 / (k * k - (2.0 * math.pi * m / L) ** 2)
        u_exact = [math.sin(2.0 * math.pi * m * x / L) * factor for x in xs]

        err = max(abs(u[i] - u_exact[i]) for i in range(N))
        self.assertLess(err, 1e-10, f"Maximum error {err}")

    def test_random_rhs(self):
        """Round‑trip test: apply operator to the computed solution."""
        N = 128
        L = 2.0 * math.pi
        k = 5.0
        random.seed(0)
        f = [random.uniform(-1.0, 1.0) for _ in range(N)]

        solver = HelmholtzSolver1D(N, L, k)
        u = solver.solve(f)
        f_rec = solver.apply_operator(u)

        err = max(abs(f[i] - f_rec[i]) for i in range(N))
        self.assertLess(err, 1e-10, f"Round‑trip error {err}")

    def test_resonant_mode(self):
        """When k matches a Fourier mode, the solver should zero that component."""
        N = 32
        L = 1.0
        # Choose k such that it equals the wave number of mode n=4
        n_res = 4
        omega_res = 2.0 * math.pi * n_res / L
        k = abs(omega_res)  # resonance
        xs = [i * L / N for i in range(N)]
        f = [math.sin(2.0 * math.pi * n_res * x / L) for x in xs]

        solver = HelmholtzSolver1D(N, L, k)
        u = solver.solve(f)

        # The resonant component is set to zero, so solution should be identically zero.
        max_u = max(abs(val) for val in u)
        self.assertLess(max_u, 1e-12, f"Resonant solution not zero (max {max_u})")

if __name__ == '__main__':
    unittest.main()

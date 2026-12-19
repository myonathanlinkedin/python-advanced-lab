import math
from typing import List
from .types import Grid
from .engine import HelmholtzSolver

def _generate_rhs(grid: Grid, m: int, n: int, alpha: float) -> List[List[float]]:
    """
    Build the right‑hand side f = (∇² + α²) u_exact for the analytic solution
        u_exact(x, y) = sin(2π m x) * sin(2π n y)
    on the unit square with periodic BC.
    """
    N = grid.size
    h = grid.spacing
    u_exact = [[0.0] * N for _ in range(N)]
    f = [[0.0] * N for _ in range(N)]

    factor = 2.0 * math.pi
    lap_coeff = -(factor ** 2) * (m * m + n * n)  # eigenvalue of Laplacian

    for i in range(N):
        x = i * h
        sin_mx = math.sin(factor * m * x)
        for j in range(N):
            y = j * h
            sin_ny = math.sin(factor * n * y)
            u_val = sin_mx * sin_ny
            u_exact[i][j] = u_val
            f[i][j] = (lap_coeff + alpha * alpha) * u_val
    return f, u_exact


def _max_abs_error(a: List[List[float]], b: List[List[float]]) -> float:
    """Maximum absolute difference between two matrices."""
    N = len(a)
    max_err = 0.0
    for i in range(N):
        for j in range(N):
            err = abs(a[i][j] - b[i][j])
            if err > max_err:
                max_err = err
    return max_err


def run_unit_tests() -> None:
    """Execute a suite of deterministic assertions."""
    # Test parameters
    N = 16                     # power of two
    alpha = 20.0               # choose α not resonant with (m,n) below
    m, n = 1, 2                # mode numbers for analytic solution

    grid = Grid(size=N)
    f, u_exact = _generate_rhs(grid, m, n, alpha)

    solver = HelmholtzSolver(grid, alpha)
    u_num = solver.solve(f)

    err = _max_abs_error(u_num, u_exact)
    # The analytical solution is recovered up to floating‑point noise.
    assert err < 1e-6, f"Maximum error {err:.2e} exceeds tolerance"

    # Additional edge case: verify that a zero RHS yields zero solution.
    zero_rhs = [[0.0] * N for _ in range(N)]
    u_zero = solver.solve(zero_rhs)
    assert _max_abs_error(u_zero, [[0.0] * N for _ in range(N)]) < 1e-12

    # Verify that the denominator preparation raises on resonance.
    resonant_alpha = math.sqrt((2.0 * math.pi) ** 2 * (m * m + n * n))
    try:
        HelmholtzSolver(grid, resonant_alpha)
        assert False, "Resonant alpha should have raised ZeroDivisionError"
    except ZeroDivisionError:
        pass

    print("All unit tests passed.")


if __name__ == "__main__":
    run_unit_tests()

import math
import cmath
from typing import List, Tuple
from .types import Matrix, Number, Grid


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fft_1d(x: List[Number]) -> List[Number]:
    """
    Cooley‑Tukey radix‑2 DIT FFT.
    Input length must be a power of two.
    Returns the unscaled forward transform.
    """
    N = len(x)
    if not _is_power_of_two(N):
        raise ValueError("FFT length must be a power of two")
    if N == 1:
        return x.copy()

    even = fft_1d(x[0::2])
    odd = fft_1d(x[1::2])

    result = [0j] * N
    for k in range(N // 2):
        twiddle = cmath.exp(-2j * math.pi * k / N)
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t
    return result


def ifft_1d(X: List[Number]) -> List[Number]:
    """
    Inverse FFT (scaled). Returns the time‑domain sequence.
    """
    N = len(X)
    if not _is_power_of_two(N):
        raise ValueError("IFFT length must be a power of two")
    # Conjugate, forward FFT, conjugate again, then scale
    conj = [x.conjugate() for x in X]
    y = fft_1d(conj)
    y = [x.conjugate() / N for x in y]
    return y


def transpose(matrix: Matrix) -> Matrix:
    """Simple transpose for rectangular matrices."""
    return [list(row) for row in zip(*matrix)]


def fft_2d(mat: Matrix) -> Matrix:
    """2‑D forward FFT using row‑column decomposition."""
    # FFT on rows
    row_fft = [fft_1d(row) for row in mat]
    # FFT on columns
    col_fft = transpose(row_fft)
    col_fft = [fft_1d(col) for col in col_fft]
    return transpose(col_fft)


def ifft_2d(mat: Matrix) -> Matrix:
    """2‑D inverse FFT."""
    # IFFT on rows
    row_ifft = [ifft_1d(row) for row in mat]
    # IFFT on columns
    col_ifft = transpose(row_ifft)
    col_ifft = [ifft_1d(col) for col in col_ifft]
    return transpose(col_ifft)


class HelmholtzSolver:
    """
    Direct solver for (∇² + α²) u = f on a periodic square domain
    using the FFT. The solution is computed in O(N² log N) time.
    """

    def __init__(self, grid: Grid, alpha: float):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.grid = grid
        self.alpha = alpha
        self.kx, self.ky = self.grid.wave_numbers()
        self._prepare_denominator()

    def _prepare_denominator(self) -> None:
        """Pre‑compute the spectral denominator (α² - |k|²)."""
        N = self.grid.size
        self.denominator: List[List[float]] = [[0.0] * N for _ in range(N)]
        for i, kxi in enumerate(self.kx):
            for j, kyj in enumerate(self.ky):
                k_sq = kxi * kxi + kyj * kyj
                denom = self.alpha * self.alpha - k_sq
                if abs(denom) < 1e-14:
                    raise ZeroDivisionError(
                        f"Resonant mode encountered at (i={i}, j={j}) "
                        f"with |k|² = {k_sq:.3e} ≈ α²"
                    )
                self.denominator[i][j] = denom

    def solve(self, f: List[List[float]]) -> List[List[float]]:
        """
        Solve (∇² + α²) u = f.
        `f` must be a square real matrix of size grid.size.
        Returns the real part of the solution u.
        """
        N = self.grid.size
        if len(f) != N or any(len(row) != N for row in f):
            raise ValueError("Right‑hand side matrix size mismatch with grid")

        # Cast to complex matrix for FFT
        f_complex: Matrix = [[complex(val, 0.0) for val in row] for row in f]

        # Forward transform
        f_hat = fft_2d(f_complex)

        # Spectral division
        u_hat: Matrix = [[0j] * N for _ in range(N)]
        for i in range(N):
            for j in range(N):
                u_hat[i][j] = f_hat[i][j] / self.denominator[i][j]

        # Inverse transform
        u = ifft_2d(u_hat)

        # Return real part (imaginary part should be ~0)
        return [[u[i][j].real for j in range(N)] for i in range(N)]

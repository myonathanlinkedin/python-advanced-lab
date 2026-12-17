import math
import cmath
from typing import List, Sequence

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0

def _bit_reverse_copy(a: List[complex]) -> List[complex]:
    n = len(a)
    result = [0j] * n
    bits = n.bit_length() - 1
    for i in range(n):
        rev = 0
        for j in range(bits):
            rev = (rev << 1) | ((i >> j) & 1)
        result[rev] = a[i]
    return result

def fft(x: Sequence[complex]) -> List[complex]:
    """Cooley‑Tukey radix‑2 DIT FFT. Input length must be a power of two."""
    n = len(x)
    if not _is_power_of_two(n):
        raise ValueError("FFT length must be a power of two")
    a = _bit_reverse_copy(list(x))
    m = 2
    while m <= n:
        theta = -2.0 * math.pi / m
        wm = cmath.exp(theta * 1j)
        for k in range(0, n, m):
            w = 1.0 + 0j
            for j in range(m // 2):
                t = w * a[k + j + m // 2]
                u = a[k + j]
                a[k + j] = u + t
                a[k + j + m // 2] = u - t
                w *= wm
        m <<= 1
    return a

def ifft(X: Sequence[complex]) -> List[complex]:
    """Inverse FFT using the forward transform."""
    n = len(X)
    conj = [x.conjugate() for x in X]
    y = fft(conj)
    return [ (val.conjugate() / n) for val in y ]

class HelmholtzSolver1D:
    """
    Direct spectral solver for (d²/dx² + k²) u = f on a periodic interval [0, L].
    The method uses FFT to diagonalise the Laplacian.
    """
    def __init__(self, N: int, L: float, k: float):
        if not _is_power_of_two(N):
            raise ValueError("N must be a power of two for the FFT")
        self.N = N
        self.L = L
        self.k = k
        # wave numbers consistent with FFT ordering (0,1,...,N/2-1,-N/2,...,-1)
        self._omega = [
            2.0 * math.pi * (n if n < N // 2 else n - N) / L
            for n in range(N)
        ]

    def solve(self, f: Sequence[float]) -> List[float]:
        """Return the real‑valued solution u for a given RHS f."""
        if len(f) != self.N:
            raise ValueError("Length of f must equal N")
        f_complex = [complex(val, 0.0) for val in f]
        f_hat = fft(f_complex)

        u_hat: List[complex] = []
        for n, f_n in enumerate(f_hat):
            denom = self.k * self.k - self._omega[n] * self._omega[n]
            if abs(denom) < 1e-14:
                # Exact resonance (k matches a Fourier mode); set coefficient to zero.
                u_hat.append(0j)
            else:
                u_hat.append(f_n / denom)

        u_complex = ifft(u_hat)
        return [val.real for val in u_complex]

    def apply_operator(self, u: Sequence[float]) -> List[float]:
        """
        Compute (d²/dx² + k²) u using the same spectral discretisation.
        Useful for verification that solve() indeed inverts the operator.
        """
        if len(u) != self.N:
            raise ValueError("Length of u must equal N")
        u_complex = [complex(val, 0.0) for val in u]
        u_hat = fft(u_complex)

        fu_hat: List[complex] = []
        for n, u_n in enumerate(u_hat):
            factor = -self._omega[n] * self._omega[n] + self.k * self.k
            fu_hat.append(u_n * factor)

        fu_complex = ifft(fu_hat)
        return [val.real for val in fu_complex]

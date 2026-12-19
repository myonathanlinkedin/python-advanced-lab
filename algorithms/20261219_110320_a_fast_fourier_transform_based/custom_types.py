from dataclasses import dataclass
from typing import List, Tuple

Number = complex  # FFT works with complex numbers
Matrix = List[List[Number]]


@dataclass(frozen=True)
class Grid:
    """Uniform square grid for 2‑D problems."""
    size: int  # number of points per dimension (must be power of two)
    length: float = 1.0  # physical length of the domain (assumed square)

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("grid size must be positive")
        if (self.size & (self.size - 1)) != 0:
            raise ValueError("grid size must be a power of two for FFT")
        if self.length <= 0:
            raise ValueError("grid length must be positive")

    @property
    def spacing(self) -> float:
        """Grid spacing Δx = Δy."""
        return self.length / self.size

    def wave_numbers(self) -> Tuple[List[float], List[float]]:
        """
        Return the discrete wave numbers (k_x, k_y) for each index.
        The ordering follows the standard FFT output (0,1,…,N/2-1,-N/2,…,-1).
        """
        N = self.size
        L = self.length
        factor = 2.0 * 3.141592653589793 / L
        ks = []
        half = N // 2
        for i in range(N):
            if i < half:
                ks.append(factor * i)
            else:
                ks.append(factor * (i - N))
        return ks, ks

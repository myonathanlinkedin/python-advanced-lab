import unittest
import math
import cmath
import random
from core import fft, ifft

def naive_dft(x: list[complex]) -> list[complex]:
    """Compute the discrete Fourier transform naively."""
    n = len(x)
    return [sum(x[k] * cmath.exp(-2j * math.pi * j * k / n) for k in range(n)) for j in range(n)]

class TestFFT(unittest.TestCase):
    def assertComplexAlmostEqual(self, a: complex, b: complex, tol=1e-9):
        self.assertAlmostEqual(a.real, b.real, delta=tol)
        self.assertAlmostEqual(a.imag, b.imag, delta=tol)

    def test_fft_small(self):
        x = [0+0j, 1+0j, 0+0j, 0+0j]
        y = fft(x)
        expected = [1+0j, 0-1j, -1+0j, 0+1j]
        for a, b in zip(y, expected):
            self.assertComplexAlmostEqual(a, b)

    def test_fft_real(self):
        x = [1+0j, 2+0j, 3+0j, 4+0j]
        y = fft(x)
        expected = naive_dft(x)
        for a, b in zip(y, expected):
            self.assertComplexAlmostEqual(a, b)

    def test_ifft(self):
        x = [1+0j, 2+0j, 3+0j, 4+0j]
        y = fft(x)
        z = ifft(y)
        for a, b in zip(z, x):
            self.assertComplexAlmostEqual(a, b)

    def test_fft_ifft_identity(self):
        for _ in range(5):
            n = 8
            x = [random.uniform(-10, 10) + random.uniform(-10, 10) * 1j for _ in range(n)]
            y = fft(x)
            z = ifft(y)
            for a, b in zip(z, x):
                self.assertComplexAlmostEqual(a, b)

    def test_fft_length_not_power_of_two(self):
        with self.assertRaises(ValueError):
            fft([1, 2, 3])

    def test_fft_empty(self):
        with self.assertRaises(ValueError):
            fft([])

    def test_fft_single(self):
        x = [1+0j]
        y = fft(x)
        self.assertComplexAlmostEqual(y[0], 1+0j)

    def test_fft_all_ones(self):
        x = [1+0j] * 4
        y = fft(x)
        expected = [4+0j, 0+0j, 0+0j, 0+0j]
        for a, b in zip(y, expected):
            self.assertComplexAlmostEqual(a, b)

    def test_fft_all_zeros(self):
        x = [0+0j] * 4
        y = fft(x)
        for a in y:
            self.assertComplexAlmostEqual(a, 0+0j)

    def test_ifft_fft_identity(self):
        for _ in range(5):
            n = 8
            x = [random.uniform(-10, 10) + random.uniform(-10, 10) * 1j for _ in range(n)]
            y = ifft(x)
            z = fft(y)
            for a, b in zip(z, x):
                self.assertComplexAlmostEqual(a, b)

    def test_fft_conjugate_symmetry(self):
        x = [1+2j, 3+4j, 5+6j, 7+8j]
        y = fft(x)
        y_conj = [c.conjugate() for c in y]
        z = ifft(y_conj)
        for a, b in zip(z, x):
            self.assertComplexAlmostEqual(a, b)

    def test_ifft_of_fft_of_ones(self):
        x = [1+0j] * 4
        y = fft(x)
        z = ifft(y)
        for a, b in zip(z, x):
            self.assertComplexAlmostEqual(a, b)

    def test_fft_of_ones(self):
        x = [1+0j] * 4
        y = fft(x)
        expected = [4+0j, 0+0j, 0+0j, 0+0j]
        for a, b in zip(y, expected):
            self.assertComplexAlmostEqual(a, b)

    def test_ifft_of_ones(self):
        x = [1+0j] * 4
        y = ifft(x)
        expected = [0.25+0j, 0.25+0j, 0.25+0j, 0.25+0j]
        for a, b in zip(y, expected):
            self.assertComplexAlmostEqual(a, b)

if __name__ == '__main__':
    unittest.main()

import math
from typing import List

def bit_reverse_indices(n: int) -> List[int]:
    """Return list of bit-reversed indices for length n (power of 2)."""
    log2_n = n.bit_length() - 1
    rev = [0] * n
    for i in range(n):
        rev_i = 0
        x = i
        for _ in range(log2_n):
            rev_i = (rev_i << 1) | (x & 1)
            x >>= 1
        rev[i] = rev_i
    return rev

def fft(a: List[complex]) -> List[complex]:
    """Cooley–Tukey radix‑2 FFT. Input length must be a power of 2."""
    n = len(a)
    if n == 0:
        raise ValueError("Input list must not be empty")
    if n & (n - 1) != 0:
        raise ValueError("Length of input must be a power of 2")
    a = list(a)  # avoid mutating caller
    indices = bit_reverse_indices(n)
    for i in range(n):
        j = indices[i]
        if i < j:
            a[i], a[j] = a[j], a[i]
    m = 2
    while m <= n:
        half_m = m // 2
        theta = -2 * math.pi / m
        w_m = complex(math.cos(theta), math.sin(theta))
        for k in range(0, n, m):
            w = 1 + 0j
            for j in range(half_m):
                t = w * a[k + j + half_m]
                u = a[k + j]
                a[k + j] = u + t
                a[k + j + half_m] = u - t
                w *= w_m
        m <<= 1
    return a

def ifft(a: List[complex]) -> List[complex]:
    """Inverse FFT using the conjugate trick. Input length must be a power of 2."""
    n = len(a)
    if n == 0:
        raise ValueError("Input list must not be empty")
    if n & (n - 1) != 0:
        raise ValueError("Length of input must be a power of 2")
    a_conj = [x.conjugate() for x in a]
    y = fft(a_conj)
    return [x.conjugate() / n for x in y]

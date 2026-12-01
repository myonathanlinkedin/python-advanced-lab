"""
core.py
Implementation of Strassen's fast matrix multiplication algorithm with
fallback to the classical O(n³) method for small matrices.
All operations are pure Python using only the standard library.
"""

from __future__ import annotations
from typing import List, Tuple
import math

Matrix = List[List[int]]  # Using int for simplicity; can be extended to float


def _next_power_of_two(x: int) -> int:
    """Return the smallest power of two >= x."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def _add(A: Matrix, B: Matrix) -> Matrix:
    """Element‑wise addition of two matrices of equal dimensions."""
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def _sub(A: Matrix, B: Matrix) -> Matrix:
    """Element‑wise subtraction of two matrices of equal dimensions."""
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def _split(M: Matrix) -> Tuple[Matrix, Matrix, Matrix, Matrix]:
    """
    Split a square matrix into four quadrants.
    Returns (top‑left, top‑right, bottom‑left, bottom‑right).
    """
    n = len(M)
    mid = n // 2
    A11 = [row[:mid] for row in M[:mid]]
    A12 = [row[mid:] for row in M[:mid]]
    A21 = [row[:mid] for row in M[mid:]]
    A22 = [row[mid:] for row in M[mid:]]
    return A11, A12, A21, A22


def _combine(C11: Matrix, C12: Matrix, C21: Matrix, C22: Matrix) -> Matrix:
    """Combine four quadrants into a single square matrix."""
    top = [c11 + c12 for c11, c12 in zip(C11, C12)]
    bottom = [c21 + c22 for c21, c22 in zip(C21, C22)]
    return top + bottom


def _naive_mul(A: Matrix, B: Matrix) -> Matrix:
    """Classic O(n³) matrix multiplication for square matrices."""
    n = len(A)
    result = [[0] * n for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        for k in range(n):
            aik = Ai[k]
            if aik == 0:
                continue
            Bk = B[k]
            for j in range(n):
                result[i][j] += aik * Bk[j]
    return result


def _strassen(A: Matrix, B: Matrix, cutoff: int = 64) -> Matrix:
    """
    Recursive Strassen multiplication.
    For matrices of size <= cutoff, fall back to the naive algorithm.
    """
    n = len(A)
    if n <= cutoff:
        return _naive_mul(A, B)

    # Split matrices into quadrants
    A11, A12, A21, A22 = _split(A)
    B11, B12, B21, B22 = _split(B)

    # Compute the 7 products (M1 … M7)
    M1 = _strassen(_add(A11, A22), _add(B11, B22), cutoff)
    M2 = _strassen(_add(A21, A22), B11, cutoff)
    M3 = _strassen(A11, _sub(B12, B22), cutoff)
    M4 = _strassen(A22, _sub(B21, B11), cutoff)
    M5 = _strassen(_add(A11, A12), B22, cutoff)
    M6 = _strassen(_sub(A21, A11), _add(B11, B12), cutoff)
    M7 = _strassen(_sub(A12, A22), _add(B21, B22), cutoff)

    # Combine intermediate products into result quadrants
    C11 = _add(_sub(_add(M1, M4), M5), M7)
    C12 = _add(M3, M5)
    C21 = _add(M2, M4)
    C22 = _add(_sub(_add(M1, M3), M2), M6)

    return _combine(C11, C12, C21, C22)


def _pad_matrix(M: Matrix, target_size: int) -> Matrix:
    """Pad a rectangular matrix with zeros to become target_size × target_size."""
    rows = len(M)
    cols = len(M[0]) if rows else 0
    padded = [[0] * target_size for _ in range(target_size)]
    for i in range(rows):
        padded[i][:cols] = M[i][:]
    return padded


def _unpad_matrix(M: Matrix, rows: int, cols: int) -> Matrix:
    """Trim a padded square matrix back to the requested dimensions."""
    return [row[:cols] for row in M[:rows]]


def multiply(A: Matrix, B: Matrix) -> Matrix:
    """
    Public entry point for matrix multiplication.
    Works for any compatible rectangular integer matrices.
    Internally uses Strassen's algorithm with zero‑padding.
    """
    if not A or not B:
        raise ValueError("Input matrices must be non‑empty")
    a_rows, a_cols = len(A), len(A[0])
    b_rows, b_cols = len(B), len(B[0])
    if a_cols != b_rows:
        raise ValueError("Incompatible dimensions for multiplication")

    # Determine padding size (next power of two of the largest dimension)
    size = _next_power_of_two(max(a_rows, a_cols, b_cols))

    # Pad both matrices to size × size
    A_pad = _pad_matrix(A, size)
    B_pad = _pad_matrix(B, size)

    # Compute product using Strassen
    C_pad = _strassen(A_pad, B_pad)

    # Trim to the actual result size (a_rows × b_cols)
    return _unpad_matrix(C_pad, a_rows, b_cols)


__all__ = ["multiply"]

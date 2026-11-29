from __future__ import annotations
from typing import List, TypeVar, Generic, Sequence, Tuple
from copy import deepcopy

from custom_types import Matrix, T

def _validate_matrix(matrix: Matrix[T]) -> Tuple[int, int]:
    """
    Validate that the matrix is well-formed (all rows have the same length).
    Returns (row_count, col_count).
    Raises ValueError on malformed input.
    """
    if not isinstance(matrix, list):
        raise ValueError("Matrix must be a list of lists.")
    if len(matrix) == 0:
        return 0, 0
    row_len = len(matrix[0])
    for idx, row in enumerate(matrix):
        if not isinstance(row, list):
            raise ValueError(f"Row {idx} is not a list.")
        if len(row) != row_len:
            raise ValueError(f"All rows must have the same length; row 0 has length {row_len} but row {idx} has length {len(row)}.")
    return len(matrix), row_len

def rotate_clockwise(matrix: Matrix[T]) -> Matrix[T]:
    """
    Return a new matrix that is the 90-degree clockwise rotation of the input.
    Works for any rectangular matrix.
    Time: O(m*n), Space: O(m*n) for the new matrix.
    """
    rows, cols = _validate_matrix(matrix)
    if rows == 0 or cols == 0:
        return []
    # New matrix will have dimensions cols x rows
    rotated: Matrix[T] = [[None for _ in range(rows)] for _ in range(cols)]  # type: ignore
    for r in range(rows):
        for c in range(cols):
            rotated[c][rows - 1 - r] = matrix[r][c]
    return rotated

def rotate_counterclockwise(matrix: Matrix[T]) -> Matrix[T]:
    """
    Return a new matrix that is the 90-degree counter‑clockwise rotation of the input.
    Works for any rectangular matrix.
    Time: O(m*n), Space: O(m*n).
    """
    rows, cols = _validate_matrix(matrix)
    if rows == 0 or cols == 0:
        return []
    rotated: Matrix[T] = [[None for _ in range(rows)] for _ in range(cols)]  # type: ignore
    for r in range(rows):
        for c in range(cols):
            rotated[cols - 1 - c][r] = matrix[r][c]
    return rotated

def rotate_clockwise_inplace(square: Matrix[T]) -> None:
    """
    Rotate a square matrix 90 degrees clockwise in place.
    Modifies the matrix directly.
    Time: O(n^2), Space: O(1).
    Raises ValueError if the matrix is not square.
    """
    n_rows, n_cols = _validate_matrix(square)
    if n_rows != n_cols:
        raise ValueError("In‑place rotation requires a square matrix.")
    n = n_rows
    # Process layers from outermost to innermost
    for layer in range(n // 2):
        first = layer
        last = n - 1 - layer
        for i in range(first, last):
            offset = i - first
            top = square[first][i]  # save top
            # left -> top
            square[first][i] = square[last - offset][first]
            # bottom -> left
            square[last - offset][first] = square[last][last - offset]
            # right -> bottom
            square[last][last - offset] = square[i][last]
            # top (saved) -> right
            square[i][last] = top

def rotate_counterclockwise_inplace(square: Matrix[T]) -> None:
    """
    Rotate a square matrix 90 degrees counter‑clockwise in place.
    Modifies the matrix directly.
    Time: O(n^2), Space: O(1).
    Raises ValueError if the matrix is not square.
    """
    n_rows, n_cols = _validate_matrix(square)
    if n_rows != n_cols:
        raise ValueError("In‑place rotation requires a square matrix.")
    n = n_rows
    for layer in range(n // 2):
        first = layer
        last = n - 1 - layer
        for i in range(first, last):
            offset = i - first
            top = square[first][i]
            # right -> top
            square[first][i] = square[i][last]
            # bottom -> right
            square[i][last] = square[last][last - offset]
            # left -> bottom
            square[last][last - offset] = square[last - offset][first]
            # top (saved) -> left
            square[last - offset][first] = top

import sys
from typing import List, Any

from custom_types import Matrix
from engine import (
    rotate_clockwise,
    rotate_counterclockwise,
    rotate_clockwise_inplace,
    rotate_counterclockwise_inplace,
)

def _assert_equal(actual: Any, expected: Any, msg: str = "") -> None:
    if actual != expected:
        raise AssertionError(msg or f"Assertion failed: {actual!r} != {expected!r}")

def _run_unit_tests() -> None:
    # Test 1: Empty matrix
    empty: Matrix[int] = []
    _assert_equal(rotate_clockwise(empty), [])
    _assert_equal(rotate_counterclockwise(empty), [])

    # Test 2: 1x1 matrix
    one = [[42]]
    _assert_equal(rotate_clockwise(one), [[42]])
    _assert_equal(rotate_counterclockwise(one), [[42]])
    # In‑place should leave it unchanged
    cw_one = [row[:] for row in one]
    rotate_clockwise_inplace(cw_one)
    _assert_equal(cw_one, one)
    ccw_one = [row[:] for row in one]
    rotate_counterclockwise_inplace(ccw_one)
    _assert_equal(ccw_one, one)

    # Test 3: Square 3x3 matrix
    square = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    expected_cw = [
        [7, 4, 1],
        [8, 5, 2],
        [9, 6, 3],
    ]
    expected_ccw = [
        [3, 6, 9],
        [2, 5, 8],
        [1, 4, 7],
    ]
    _assert_equal(rotate_clockwise(square), expected_cw)
    _assert_equal(rotate_counterclockwise(square), expected_ccw)

    # In‑place rotations
    cw_inplace = [row[:] for row in square]
    rotate_clockwise_inplace(cw_inplace)
    _assert_equal(cw_inplace, expected_cw)

    ccw_inplace = [row[:] for row in square]
    rotate_counterclockwise_inplace(ccw_inplace)
    _assert_equal(ccw_inplace, expected_ccw)

    # Test 4: Rectangular 2x3 matrix
    rect = [
        [1, 2, 3],
        [4, 5, 6],
    ]
    expected_rect_cw = [
        [4, 1],
        [5, 2],
        [6, 3],
    ]
    expected_rect_ccw = [
        [3, 6],
        [2, 5],
        [1, 4],
    ]
    _assert_equal(rotate_clockwise(rect), expected_rect_cw)
    _assert_equal(rotate_counterclockwise(rect), expected_rect_ccw)

    # Test 5: Rectangular 3x2 matrix
    rect2 = [
        [1, 2],
        [3, 4],
        [5, 6],
    ]
    expected_rect2_cw = [
        [5, 3, 1],
        [6, 4, 2],
    ]
    expected_rect2_ccw = [
        [2, 4, 6],
        [1, 3, 5],
    ]
    _assert_equal(rotate_clockwise(rect2), expected_rect2_cw)
    _assert_equal(rotate_counterclockwise(rect2), expected_rect2_ccw)

    # Test 6: Non‑square in‑place attempt should raise
    try:
        rotate_clockwise_inplace(rect)
        raise AssertionError("Expected ValueError for non‑square in‑place rotation")
    except ValueError:
        pass

    try:
        rotate_counterclockwise_inplace(rect2)
        raise AssertionError("Expected ValueError for non‑square in‑place rotation")
    except ValueError:
        pass

    # Test 7: Malformed matrix (jagged rows) should raise
    malformed = [
        [1, 2],
        [3],
    ]
    try:
        rotate_clockwise(malformed)
        raise AssertionError("Expected ValueError for malformed matrix")
    except ValueError:
        pass

    print("All unit tests passed.")

def _demo() -> None:
    """
    Simple interactive demo printing original and rotated matrices.
    """
    matrix = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ]
    print("Original matrix:")
    for row in matrix:
        print(row)

    cw = rotate_clockwise(matrix)
    print("\nClockwise 90°:")
    for row in cw:
        print(row)

    ccw = rotate_counterclockwise(matrix)
    print("\nCounter‑clockwise 90°:")
    for row in ccw:
        print(row)

    # In‑place on a square matrix
    square = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    print("\nSquare matrix before in‑place clockwise rotation:")
    for row in square:
        print(row)
    rotate_clockwise_inplace(square)
    print("After in‑place clockwise rotation:")
    for row in square:
        print(row)

if __name__ == "__main__":
    _run_unit_tests()
    _demo()

from __future__ import annotations
from typing import List, Callable, Protocol, runtime_checkable

Matrix = List[List[float]]
Vector = List[float]
BasisFunction = Callable[[float], float]

@runtime_checkable
class ApproximationResult(Protocol):
    coefficients: Vector
    basis_functions: List[BasisFunction]
    xs: List[float]
    ys: List[float]

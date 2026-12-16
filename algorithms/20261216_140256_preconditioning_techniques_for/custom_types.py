from dataclasses import dataclass
from typing import List, Tuple

# Simple alias for a dense matrix using nested Python lists
Matrix = List[List[float]]

@dataclass(frozen=True)
class SylvesterProblem:
    """
    Represents a generalized Sylvester equation of the form
        A·X·Bᵀ + C·X·Dᵀ = E
    where all matrices are real dense matrices.
    """
    A: Matrix
    B: Matrix
    C: Matrix
    D: Matrix
    E: Matrix

@dataclass(frozen=True)
class Preconditioner:
    """
    Diagonal left and right scaling matrices.
    L and R are square diagonal matrices stored as 1‑D vectors
    (the diagonal entries).  The actual matrices are
        diag(L) and diag(R).
    """
    L: List[float]   # left scaling diagonal
    R: List[float]   # right scaling diagonal

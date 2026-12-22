from dataclasses import dataclass
from typing import List, Tuple, Any


@dataclass(frozen=True)
class BlockInfo:
    """Metadata for a block of the input vector."""
    start: int               # inclusive start index
    end: int                 # exclusive end index
    max_value: float         # maximum value inside the block
    max_index: int           # index of the maximum value inside the original vector


@dataclass(frozen=True)
class Candidate:
    """A candidate element that survived the coarse filtering stage."""
    index: int
    value: float

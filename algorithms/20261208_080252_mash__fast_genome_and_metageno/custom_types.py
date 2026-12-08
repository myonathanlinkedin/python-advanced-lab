from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class MinHashParams:
    """Parameters for MinHash sketching."""
    kmer_size: int
    num_hashes: int
    seed: int = 42

@dataclass(frozen=True)
class MinHashSketch:
    """A MinHash sketch consisting of a list of minimum hash values."""
    min_hashes: List[int]

from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass(frozen=True)
class PrefixEntry:
    """
    Immutable representation of a cached prefix and its associated output.
    """
    prefix: str
    output: str

@dataclass
class CacheState:
    """
    Internal state of the PrefixCache.
    """
    capacity: int
    entries: Dict[str, PrefixEntry] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)  # Maintains LRU order
    metastable: bool = False

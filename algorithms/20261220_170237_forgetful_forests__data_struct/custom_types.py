from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple, Dict, Any

# A single data point in the stream.
# features: list of numeric values (float)
# label: integer class label (e.g., 0 or 1)
Sample = Tuple[List[float], int]

# Helper type for class count dictionaries.
ClassCounts = Counter[int]

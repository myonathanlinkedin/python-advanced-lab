from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Set, Tuple, Optional


@dataclass
class Graph:
    """
    Simple undirected unweighted graph using adjacency sets.
    Vertices are identified by non‑negative integers.
    """
    adjacency: Dict[int, Set[int]] = field(default_factory=dict)

    def add_edge(self, u: int, v: int) -> None:
        if u == v:
            raise ValueError("Self‑loops are not supported.")
        self.adjacency.setdefault(u, set()).add(v)
        self.adjacency.setdefault(v, set()).add(u)

    def remove_edge(self, u: int, v: int) -> None:
        self.adjacency.get(u, set()).discard(v)
        self.adjacency.get(v, set()).discard(u)
        # Clean up isolated vertices
        if u in self.adjacency and not self.adjacency[u]:
            del self.adjacency[u]
        if v in self.adjacency and not self.adjacency[v]:
            del self.adjacency[v]

    def vertices(self) -> Set[int]:
        return set(self.adjacency.keys())

    def edges(self) -> Set[Tuple[int, int]]:
        seen: Set[Tuple[int, int]] = set()
        for u, nbrs in self.adjacency.items():
            for v in nbrs:
                if (v, u) not in seen:
                    seen.add((u, v))
        return seen

    def degree(self, v: int) -> int:
        return len(self.adjacency.get(v, []))


@dataclass
class TreeNode:
    """
    Node of the hierarchical tree produced by the FRT embedding.
    Each node corresponds to a cluster of original vertices.
    """
    node_id: int
    parent: Optional[int]  # None for the root
    weight_to_parent: float  # Edge weight to the parent (0 for root)
    members: Set[int] = field(default_factory=set)  # Original vertices in this cluster
    children: Set[int] = field(default_factory=set)  # IDs of child TreeNode objects

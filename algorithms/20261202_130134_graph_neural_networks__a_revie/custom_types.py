from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

NodeId = int
FeatureVector = List[float]
AdjacencyList = Dict[NodeId, List[NodeId]]


@dataclass(frozen=True)
class Graph:
    """
    Immutable representation of a simple undirected graph with node features.
    - adjacency: mapping from node id to list of neighbor ids (self‑loops are not stored;
      they are added implicitly by the algorithm when needed).
    - features: mapping from node id to its feature vector.
    """
    adjacency: AdjacencyList
    features: Dict[NodeId, FeatureVector]

    def node_ids(self) -> List[NodeId]:
        """Return a sorted list of node identifiers."""
        return sorted(self.adjacency.keys())

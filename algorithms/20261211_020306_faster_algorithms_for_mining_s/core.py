from __future__ import annotations
from typing import Dict, List, Tuple, Set
import heapq
import math

class TimeEvolvingGraph:
    """
    Undirected weighted graph that evolves over time.
    Edges are added with a timestamp; queries for shortest paths
    consider only edges with timestamp <= query time.
    """
    def __init__(self) -> None:
        self._adj: Dict[int, List[Tuple[int, float, int]]] = {}

    def add_edge(self, u: int, v: int, weight: float, timestamp: int) -> None:
        """
        Add an undirected edge (u, v) with given weight and timestamp.
        Raises ValueError if weight is negative.
        """
        if weight < 0:
            raise ValueError("Edge weight must be non-negative for Dijkstra.")
        self._adj.setdefault(u, []).append((v, weight, timestamp))
        self._adj.setdefault(v, []).append((u, weight, timestamp))

    def nodes(self) -> Set[int]:
        """Return the set of nodes in the graph."""
        return set(self._adj.keys())

    def shortest_path(self, source: int, timestamp: int) -> Dict[int, float]:
        """
        Compute shortest path distances from source to all nodes using only
        edges with timestamp <= given timestamp.
        Returns a dictionary mapping node to distance; unreachable nodes
        are omitted.
        """
        if source not in self._adj:
            return {}
        dist: Dict[int, float] = {source: 0.0}
        heap: List[Tuple[float, int]] = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if d != dist[u]:
                continue
            for v, w, ts in self._adj[u]:
                if ts > timestamp:
                    continue
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
        return dist

    def distance(self, source: int, target: int, timestamp: int) -> float:
        """
        Return shortest path distance from source to target at given timestamp.
        Raises KeyError if source or target not in graph.
        Returns math.inf if target unreachable.
        """
        if source not in self._adj or target not in self._adj:
            raise KeyError("Source or target node not present in graph.")
        dist = self.shortest_path(source, timestamp)
        return dist.get(target, math.inf)

    def clear(self) -> None:
        """Remove all edges from the graph."""
        self._adj.clear()

    def __repr__(self) -> str:
        return f"<TimeEvolvingGraph nodes={len(self._adj)}>"

__all__ = ["TimeEvolvingGraph"]

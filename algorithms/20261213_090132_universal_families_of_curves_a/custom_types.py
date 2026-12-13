from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Set, Iterable, Optional

Vertex = Tuple[int, int]  # (x, y) coordinate on a rectangular grid


@dataclass(frozen=True, slots=True)
class Edge:
    """Undirected edge between two vertices."""
    v1: Vertex
    v2: Vertex

    def __post_init__(self) -> None:
        # Normalise ordering to make Edge hashable independent of direction
        if self.v1 > self.v2:
            object.__setattr__(self, 'v1', self.v2)
            object.__setattr__(self, 'v2', self.v1)

    def as_tuple(self) -> Tuple[Vertex, Vertex]:
        return (self.v1, self.v2)


@dataclass
class Curve:
    """A curve is a sequence of vertices that are pairwise adjacent."""
    vertices: List[Vertex]

    def edges(self) -> List[Edge]:
        """Return the list of edges traversed by the curve."""
        return [Edge(self.vertices[i], self.vertices[i + 1])
                for i in range(len(self.vertices) - 1)]

    def length(self) -> int:
        """Length measured as number of edges (unit weight)."""
        return max(0, len(self.vertices) - 1)


@dataclass
class Surface:
    """
    Combinatorial surface represented as a rectangular grid with optional
    periodic (torus) boundary conditions.
    """
    width: int
    height: int
    wrap_x: bool = False
    wrap_y: bool = False
    _adjacency: Dict[Vertex, Set[Vertex]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._build_adjacency()

    def _build_adjacency(self) -> None:
        """Populate the adjacency dictionary for all vertices."""
        for x in range(self.width):
            for y in range(self.height):
                v: Vertex = (x, y)
                neighbors: Set[Vertex] = set()
                # Right neighbor
                nx = (x + 1) % self.width if self.wrap_x else x + 1
                if nx < self.width:
                    neighbors.add((nx, y))
                # Left neighbor
                nx = (x - 1) % self.width if self.wrap_x else x - 1
                if nx >= 0:
                    neighbors.add((nx, y))
                # Up neighbor
                ny = (y + 1) % self.height if self.wrap_y else y + 1
                if ny < self.height:
                    neighbors.add((x, ny))
                # Down neighbor
                ny = (y - 1) % self.height if self.wrap_y else y - 1
                if ny >= 0:
                    neighbors.add((x, ny))
                self._adjacency[v] = neighbors

    def neighbors(self, v: Vertex) -> Set[Vertex]:
        """Return the set of adjacent vertices of v."""
        return self._adjacency.get(v, set())

    def all_vertices(self) -> Iterable[Vertex]:
        """Iterate over all vertices."""
        return self._adjacency.keys()

    def edge_exists(self, e: Edge) -> bool:
        """Check whether an undirected edge exists in the surface."""
        return e.v2 in self.neighbors(e.v1)

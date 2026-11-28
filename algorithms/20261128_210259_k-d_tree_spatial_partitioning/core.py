from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Any

Point = Tuple[float, float]
Distance = float

@dataclass
class _KDNode:
    point: Point
    left: Optional["_KDNode"] = None
    right: Optional["_KDNode"] = None
    axis: int = 0

class KDTree:
    """
    A simple 2‑dimensional K‑D tree supporting nearest‑neighbor search.
    """
    def __init__(self, points: List[Point]) -> None:
        """
        Build a K‑D tree from the given list of points.
        """
        self.k = 2  # dimensionality
        self.root: Optional[_KDNode] = self._build(points, depth=0)

    def _build(self, points: List[Point], depth: int) -> Optional[_KDNode]:
        if not points:
            return None
        axis = depth % self.k
        points.sort(key=lambda p: p[axis])
        median = len(points) // 2
        node = _KDNode(
            point=points[median],
            left=self._build(points[:median], depth + 1),
            right=self._build(points[median + 1 :], depth + 1),
            axis=axis,
        )
        return node

    def nearest_neighbor(self, target: Point) -> Optional[Point]:
        """
        Return the point in the tree that is closest to the target.
        If the tree is empty, return None.
        """
        best: Optional[Tuple[Point, Distance]] = None

        def _search(node: Optional[_KDNode]) -> None:
            nonlocal best
            if node is None:
                return
            point = node.point
            dist = self._squared_distance(point, target)
            if best is None or dist < best[1]:
                best = (point, dist)
            axis = node.axis
            diff = target[axis] - point[axis]
            close, away = (node.left, node.right) if diff < 0 else (node.right, node.left)
            _search(close)
            if diff * diff < (best[1] if best else float("inf")):
                _search(away)

        _search(self.root)
        return best[0] if best else None

    @staticmethod
    def _squared_distance(p1: Point, p2: Point) -> Distance:
        return (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2

    def __repr__(self) -> str:
        return f"KDTree({self.root})"

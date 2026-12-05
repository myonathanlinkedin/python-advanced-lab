from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)


def _point_in_rect(p: Point, r: Rect) -> bool:
    x, y = p
    xmin, ymin, xmax, ymax = r
    return xmin <= x <= xmax and ymin <= y <= ymax


def _rects_intersect(a: Rect, b: Rect) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


@dataclass
class QuadNode:
    bounds: Rect
    start: int  # inclusive index into order list
    end: int    # exclusive index
    children: Optional[Tuple[int, int, int, int]] = None  # indices of child nodes
    is_leaf: bool = True


class PackedQuadTree:
    """
    A simple packed-memory quadtree implementation.
    The tree is built once from a static point set and stored in a flat list of nodes.
    """

    def __init__(self, points: List[Point], max_depth: int = 16, leaf_capacity: int = 4) -> None:
        if not points:
            raise ValueError("Point list must contain at least one element.")
        self.points: List[Point] = points
        self.max_depth = max_depth
        self.leaf_capacity = leaf_capacity

        # Order array holds indices into self.points; it will be permuted during construction.
        self._order: List[int] = list(range(len(points)))

        # Compute global bounding box (expanded slightly to avoid zero‑area regions).
        xs, ys = zip(*points)
        eps = 1e-9
        xmin, xmax = min(xs) - eps, max(xs) + eps
        ymin, ymax = min(ys) - eps, max(ys) + eps
        self.root_bounds: Rect = (xmin, ymin, xmax, ymax)

        self.nodes: List[QuadNode] = []
        self._build(0, len(points), self.root_bounds, depth=0)

    # --------------------------------------------------------------------- #
    # Construction helpers
    # --------------------------------------------------------------------- #
    def _build(self, start: int, end: int, bounds: Rect, depth: int) -> int:
        """
        Recursively builds a node covering self._order[start:end] points.
        Returns the index of the created node in self.nodes.
        """
        node_idx = len(self.nodes)
        node = QuadNode(bounds=bounds, start=start, end=end, is_leaf=True)
        self.nodes.append(node)

        point_count = end - start
        if point_count <= self.leaf_capacity or depth >= self.max_depth:
            # Leaf node – nothing more to do.
            return node_idx

        # Subdivide bounds into four quadrants.
        xmin, ymin, xmax, ymax = bounds
        xmid = (xmin + xmax) * 0.5
        ymid = (ymin + ymax) * 0.5
        quadrants: List[Rect] = [
            (xmin, ymin, xmid, ymid),  # SW
            (xmid, ymin, xmax, ymid),  # SE
            (xmin, ymid, xmid, ymax),  # NW
            (xmid, ymid, xmax, ymax),  # NE
        ]

        # Partition indices into four buckets.
        buckets: List[List[int]] = [[], [], [], []]
        for idx in self._order[start:end]:
            px, py = self.points[idx]
            if px <= xmid:
                if py <= ymid:
                    buckets[0].append(idx)  # SW
                else:
                    buckets[2].append(idx)  # NW
            else:
                if py <= ymid:
                    buckets[1].append(idx)  # SE
                else:
                    buckets[3].append(idx)  # NE

        # If any bucket is empty we could stop early, but we continue to keep a full quadtree shape.
        child_indices: List[int] = []
        cursor = start
        for quad_idx, bucket in enumerate(buckets):
            b_len = len(bucket)
            if b_len == 0:
                child_indices.append(-1)  # sentinel for empty child
                continue
            # Write bucket back into order array.
            self._order[cursor:cursor + b_len] = bucket
            child_start = cursor
            child_end = cursor + b_len
            child_node_idx = self._build(child_start, child_end, quadrants[quad_idx], depth + 1)
            child_indices.append(child_node_idx)
            cursor += b_len

        # Update current node to internal.
        node.is_leaf = False
        node.children = tuple(child_indices)  # type: ignore[arg-type]
        return node_idx

    # --------------------------------------------------------------------- #
    # Query interface
    # --------------------------------------------------------------------- #
    def range_query(self, rect: Rect) -> List[Point]:
        """
        Returns all points lying inside the axis‑aligned rectangle `rect`.
        """
        result: List[Point] = []
        self._range_query_node(0, rect, result)
        return result

    def _range_query_node(self, node_idx: int, rect: Rect, out: List[Point]) -> None:
        node = self.nodes[node_idx]
        if not _rects_intersect(node.bounds, rect):
            return  # No overlap.

        if node.is_leaf:
            for i in range(node.start, node.end):
                pt = self.points[self._order[i]]
                if _point_in_rect(pt, rect):
                    out.append(pt)
        else:
            assert node.children is not None
            for child_idx in node.children:
                if child_idx != -1:
                    self._range_query_node(child_idx, rect, out)

    # --------------------------------------------------------------------- #
    # Utility
    # --------------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.points)

    def __repr__(self) -> str:
        return f"PackedQuadTree(num_points={len(self)}, max_depth={self.max_depth})"

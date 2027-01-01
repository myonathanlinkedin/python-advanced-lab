import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union

Point = Tuple[float, float, float]


@dataclass(frozen=True)
class BBox:
    """Axis-aligned 3‑D bounding box."""
    xmin: float
    ymin: float
    zmin: float
    xmax: float
    ymax: float
    zmax: float

    def contains(self, p: Point) -> bool:
        x, y, z = p
        return (self.xmin <= x <= self.xmax and
                self.ymin <= y <= self.ymax and
                self.zmin <= z <= self.zmax)

    def intersects(self, other: 'BBox') -> bool:
        return not (self.xmax < other.xmin or self.xmin > other.xmax or
                    self.ymax < other.ymin or self.ymin > other.ymax or
                    self.zmax < other.zmin or self.zmin > other.zmax)

    @staticmethod
    def from_point(p: Point) -> 'BBox':
        return BBox(p[0], p[1], p[2], p[0], p[1], p[2])

    @staticmethod
    def combine(a: 'BBox', b: 'BBox') -> 'BBox':
        return BBox(min(a.xmin, b.xmin), min(a.ymin, b.ymin), min(a.zmin, b.zmin),
                    max(a.xmax, b.xmax), max(a.ymax, b.ymax), max(a.zmax, b.zmax))

    def volume(self) -> float:
        return ((self.xmax - self.xmin) *
                (self.ymax - self.ymin) *
                (self.zmax - self.zmin))


class RTreeNode:
    """Node of a simple linear‑split R‑Tree."""
    def __init__(self, leaf: bool, max_entries: int = 8):
        self.leaf: bool = leaf
        self.entries: List[Tuple[BBox, Union['RTreeNode', Point]]] = []
        self.max_entries = max_entries

    def is_overflow(self) -> bool:
        return len(self.entries) > self.max_entries

    def bbox(self) -> BBox:
        b = self.entries[0][0]
        for entry in self.entries[1:]:
            b = BBox.combine(b, entry[0])
        return b


class RTree:
    """A minimal 3‑D R‑Tree with linear split."""
    def __init__(self, max_entries: int = 8):
        self.max_entries = max_entries
        self.root = RTreeNode(leaf=True, max_entries=max_entries)

    # ---------- Insertion ----------
    def insert(self, p: Point) -> None:
        leaf = self._choose_leaf(self.root, BBox.from_point(p))
        leaf.entries.append((BBox.from_point(p), p))
        self._adjust_tree(leaf)

    def _choose_leaf(self, node: RTreeNode, bbox: BBox) -> RTreeNode:
        if node.leaf:
            return node
        # Choose child requiring least enlargement
        best = None
        best_inc = math.inf
        best_vol = math.inf
        for child_bbox, child in node.entries:
            inc = BBox.combine(child_bbox, bbox).volume() - child_bbox.volume()
            if inc < best_inc or (inc == best_inc and child_bbox.volume() < best_vol):
                best = (child_bbox, child)
                best_inc = inc
                best_vol = child_bbox.volume()
        return self._choose_leaf(best[1], bbox)

    def _adjust_tree(self, node: RTreeNode) -> None:
        while True:
            if node.is_overflow():
                node, new_node = self._split(node)
                if node is self.root:
                    # create new root
                    new_root = RTreeNode(leaf=False, max_entries=self.max_entries)
                    new_root.entries.append((node.bbox(), node))
                    new_root.entries.append((new_node.bbox(), new_node))
                    self.root = new_root
                    break
                else:
                    parent = self._find_parent(self.root, node)
                    # replace old entry with updated bbox
                    for i, (bb, child) in enumerate(parent.entries):
                        if child is node:
                            parent.entries[i] = (node.bbox(), node)
                            break
                    # add new sibling
                    parent.entries.append((new_node.bbox(), new_node))
                    node = parent
            else:
                if node is self.root:
                    break
                parent = self._find_parent(self.root, node)
                # update bbox in parent entry
                for i, (bb, child) in enumerate(parent.entries):
                    if child is node:
                        parent.entries[i] = (node.bbox(), node)
                        break
                node = parent

    def _split(self, node: RTreeNode) -> Tuple[RTreeNode, RTreeNode]:
        # Linear split: pick extreme entries on each axis
        entries = node.entries
        axis = 0
        max_low = -math.inf
        min_high = math.inf
        for dim in range(3):
            low = max(entry[0].xmin if dim == 0 else
                      entry[0].ymin if dim == 1 else
                      entry[0].zmin for entry in entries)
            high = min(entry[0].xmax if dim == 0 else
                       entry[0].ymax if dim == 1 else
                       entry[0].zmax for entry in entries)
            if low - high > max_low - min_high:
                max_low, min_high, axis = low, high, dim
        # pick seeds
        seed1 = entries[0]
        seed2 = entries[1]
        max_d = -1.0
        for e1 in entries:
            for e2 in entries:
                if e1 is e2:
                    continue
                d = BBox.combine(e1[0], e2[0]).volume() - e1[0].volume() - e2[0].volume()
                if d > max_d:
                    max_d = d
                    seed1, seed2 = e1, e2
        group1 = RTreeNode(node.leaf, self.max_entries)
        group2 = RTreeNode(node.leaf, self.max_entries)
        group1.entries.append(seed1)
        group2.entries.append(seed2)
        remaining = [e for e in entries if e not in (seed1, seed2)]
        for e in remaining:
            # decide which group needs less enlargement
            inc1 = BBox.combine(group1.bbox(), e[0]).volume() - group1.bbox().volume()
            inc2 = BBox.combine(group2.bbox(), e[0]).volume() - group2.bbox().volume()
            if inc1 < inc2:
                group1.entries.append(e)
            else:
                group2.entries.append(e)
        return group1, group2

    def _find_parent(self, current: RTreeNode, target: RTreeNode) -> Optional[RTreeNode]:
        if current.leaf:
            return None
        for _, child in current.entries:
            if child is target:
                return current
            if not child.leaf:
                res = self._find_parent(child, target)
                if res:
                    return res
        return None

    # ---------- Search ----------
    def search(self, query: BBox) -> List[Point]:
        result: List[Point] = []
        self._search_node(self.root, query, result)
        return result

    def _search_node(self, node: RTreeNode, query: BBox, out: List[Point]) -> None:
        for child_bbox, child in node.entries:
            if not child_bbox.intersects(query):
                continue
            if node.leaf:
                out.append(child)  # child is a Point
            else:
                self._search_node(child, query, out)


class OctreeNode:
    """Octree node that optionally delegates to an R‑Tree when leaf capacity is exceeded."""
    def __init__(self,
                 bounds: BBox,
                 max_points: int = 32,
                 max_depth: int = 10,
                 depth: int = 0):
        self.bounds = bounds
        self.max_points = max_points
        self.max_depth = max_depth
        self.depth = depth
        self.points: List[Point] = []
        self.children: Optional[List['OctreeNode']] = None
        self.rtree: Optional[RTree] = None

    # ---------- Insertion ----------
    def insert(self, p: Point) -> None:
        if not self.bounds.contains(p):
            raise ValueError("Point out of bounds")
        if self.rtree is not None:
            self.rtree.insert(p)
            return
        if self.children is None:
            self.points.append(p)
            if len(self.points) > self.max_points and self.depth < self.max_depth:
                self._subdivide()
        else:
            child = self._select_child(p)
            child.insert(p)

    def _subdivide(self) -> None:
        """Create 8 children and redistribute points; if still too many, build R‑Tree."""
        mx = (self.bounds.xmin + self.bounds.xmax) / 2.0
        my = (self.bounds.ymin + self.bounds.ymax) / 2.0
        mz = (self.bounds.zmin + self.bounds.zmax) / 2.0
        mins = [(self.bounds.xmin, self.bounds.ymin, self.bounds.zmin),
                (self.bounds.xmin, self.bounds.ymin, mz),
                (self.bounds.xmin, my, self.bounds.zmin),
                (self.bounds.xmin, my, mz),
                (mx, self.bounds.ymin, self.bounds.zmin),
                (mx, self.bounds.ymin, mz),
                (mx, my, self.bounds.zmin),
                (mx, my, mz)]
        maxs = [(mx, my, mz),
                (mx, my, self.bounds.zmax),
                (mx, self.bounds.ymax, mz),
                (mx, self.bounds.ymax, self.bounds.zmax),
                (self.bounds.xmax, my, mz),
                (self.bounds.xmax, my, self.bounds.zmax),
                (self.bounds.xmax, self.bounds.ymax, mz),
                (self.bounds.xmax, self.bounds.ymax, self.bounds.zmax)]
        self.children = [OctreeNode(BBox(*cmin, *cmax),
                                    self.max_points,
                                    self.max_depth,
                                    self.depth + 1)
                         for cmin, cmax in zip(mins, maxs)]
        # redistribute
        for pt in self.points:
            child = self._select_child(pt)
            child.insert(pt)
        self.points = []
        # If any child still exceeds capacity after subdivision, promote R‑Tree at this node
        total = sum(len(c.points) for c in self.children if c.children is None)
        if total > self.max_points * 2:
            self.rtree = RTree()
            for child in self.children:
                self._collect_points(child, self.rtree.insert)
            self.children = None

    def _select_child(self, p: Point) -> 'OctreeNode':
        mx = (self.bounds.xmin + self.bounds.xmax) / 2.0
        my = (self.bounds.ymin + self.bounds.ymax) / 2.0
        mz = (self.bounds.zmin + self.bounds.zmax) / 2.0
        index = (0 if p[0] <= mx else 4) + (0 if p[1] <= my else 2) + (0 if p[2] <= mz else 1)
        return self.children[index]  # type: ignore

    def _collect_points(self, node: 'OctreeNode', func) -> None:
        if node.rtree is not None:
            for pt in node.rtree.search(node.bounds):
                func(pt)
        elif node.children is None:
            for pt in node.points:
                func(pt)
        else:
            for child in node.children:
                self._collect_points(child, func)

    # ---------- Range Query ----------
    def range_query(self, query: BBox) -> List[Point]:
        result: List[Point] = []
        if not self.bounds.intersects(query):
            return result
        if self.rtree is not None:
            result.extend(self.rtree.search(query))
            return result
        if self.children is None:
            result.extend([p for p in self.points if query.contains(p)])
        else:
            for child in self.children:
                result.extend(child.range_query(query))
        return result

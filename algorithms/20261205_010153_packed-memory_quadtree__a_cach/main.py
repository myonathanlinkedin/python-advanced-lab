import unittest
import random
from typing import List, Tuple

from core import PackedQuadTree, Point, Rect


def _brute_force_query(points: List[Point], rect: Rect) -> List[Point]:
    xmin, ymin, xmax, ymax = rect
    return [p for p in points if xmin <= p[0] <= xmax and ymin <= p[1] <= ymax]


class TestPackedQuadTree(unittest.TestCase):
    def test_random_points(self) -> None:
        random.seed(0)
        points: List[Point] = [(random.random(), random.random()) for _ in range(200)]
        tree = PackedQuadTree(points, max_depth=10, leaf_capacity=8)

        for _ in range(20):
            x0, x1 = sorted([random.random(), random.random()])
            y0, y1 = sorted([random.random(), random.random()])
            query_rect: Rect = (x0, y0, x1, y1)

            expected = _brute_force_query(points, query_rect)
            result = tree.range_query(query_rect)

            self.assertCountEqual(result, expected,
                                  msg=f"Mismatch for rect {query_rect}")

    def test_boundary_conditions(self) -> None:
        points = [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.0, 1.0), (1.0, 0.0)]
        tree = PackedQuadTree(points, max_depth=5, leaf_capacity=2)

        # Query that exactly matches the whole domain.
        whole = (0.0, 0.0, 1.0, 1.0)
        self.assertCountEqual(tree.range_query(whole), points)

        # Query a single corner.
        corner = (0.0, 0.0, 0.0, 0.0)
        self.assertCountEqual(tree.range_query(corner), [(0.0, 0.0)])

        # Query a line (degenerate rectangle).
        line = (0.5, 0.0, 0.5, 1.0)
        self.assertCountEqual(tree.range_query(line), [(0.5, 0.5)])

    def test_single_point(self) -> None:
        points = [(0.42, 0.99)]
        tree = PackedQuadTree(points, max_depth=3, leaf_capacity=1)

        self.assertEqual(tree.range_query((0.0, 0.0, 1.0, 1.0)), points)
        self.assertEqual(tree.range_query((0.4, 0.9, 0.5, 1.0)), points)
        self.assertEqual(tree.range_query((0.0, 0.0, 0.3, 0.3)), [])

    def test_duplicate_points(self) -> None:
        points = [(0.2, 0.2)] * 10
        tree = PackedQuadTree(points, max_depth=4, leaf_capacity=3)

        rect = (0.0, 0.0, 0.5, 0.5)
        self.assertEqual(len(tree.range_query(rect)), 10)

    def test_degenerate_bounding_box(self) -> None:
        # All points share the same coordinates; the algorithm must still build.
        points = [(0.7, 0.7) for _ in range(15)]
        tree = PackedQuadTree(points, max_depth=6, leaf_capacity=4)

        self.assertEqual(len(tree), 15)
        self.assertEqual(len(tree.range_query((0.7, 0.7, 0.7, 0.7))), 15)


if __name__ == "__main__":
    unittest.main()

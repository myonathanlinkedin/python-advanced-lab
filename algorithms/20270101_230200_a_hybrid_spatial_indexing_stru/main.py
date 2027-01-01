import random
import unittest
from typing import List, Tuple

# Import from core
from core import OctreeNode, BBox, Point

class TestHybridSpatialIndex(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = BBox(0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
        self.octree = OctreeNode(self.bounds, max_points=16, max_depth=8)

        # generate deterministic point cloud
        random.seed(42)
        self.points: List[Point] = [(random.uniform(0, 100),
                                     random.uniform(0, 100),
                                     random.uniform(0, 100)) for _ in range(5000)]
        for p in self.points:
            self.octree.insert(p)

    def test_bruteforce_vs_query(self) -> None:
        # random query boxes
        for _ in range(20):
            x0 = random.uniform(0, 80)
            y0 = random.uniform(0, 80)
            z0 = random.uniform(0, 80)
            size = random.uniform(5, 20)
            query = BBox(x0, y0, z0, x0 + size, y0 + size, z0 + size)
            expected = [p for p in self.points if query.contains(p)]
            result = self.octree.range_query(query)
            self.assertCountEqual(result, expected,
                                  msg=f"Mismatch for query {query}")

    def test_insert_out_of_bounds(self) -> None:
        with self.assertRaises(ValueError):
            self.octree.insert((-1.0, -1.0, -1.0))

    def test_empty_query(self) -> None:
        empty_bounds = BBox(200, 200, 200, 210, 210, 210)
        self.assertEqual(self.octree.range_query(empty_bounds), [])

    def test_all_points_retrievable(self) -> None:
        full_query = self.bounds
        result = self.octree.range_query(full_query)
        self.assertCountEqual(result, self.points)

if __name__ == '__main__':
    unittest.main()

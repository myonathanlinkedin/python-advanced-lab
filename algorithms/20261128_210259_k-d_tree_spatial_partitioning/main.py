import unittest
import random
from core import KDTree, Point

class TestKDTree(unittest.TestCase):
    def test_empty_tree(self):
        tree = KDTree([])
        self.assertIsNone(tree.nearest_neighbor((0.0, 0.0)))

    def test_single_point(self):
        tree = KDTree([(1.5, -2.3)])
        self.assertEqual(tree.nearest_neighbor((0.0, 0.0)), (1.5, -2.3))

    def test_known_points(self):
        points = [(2, 3), (5, 4), (9, 6), (4, 7), (8, 1), (7, 2)]
        tree = KDTree(points)
        query = (9, 2)
        expected = (8, 1)  # closest by Euclidean distance
        self.assertEqual(tree.nearest_neighbor(query), expected)

    def test_random_points_brute_force(self):
        random.seed(42)
        points = [(random.uniform(-10, 10), random.uniform(-10, 10)) for _ in range(100)]
        tree = KDTree(points)
        for _ in range(20):
            query = (random.uniform(-10, 10), random.uniform(-10, 10))
            # brute force
            best = min(points, key=lambda p: (p[0] - query[0]) ** 2 + (p[1] - query[1]) ** 2)
            self.assertEqual(tree.nearest_neighbor(query), best)

    def test_multiple_queries(self):
        points = [(0, 0), (1, 1), (2, 2), (3, 3)]
        tree = KDTree(points)
        queries = [(-1, -1), (1.5, 1.5), (4, 4)]
        expected = [(0, 0), (1, 1), (3, 3)]
        for q, e in zip(queries, expected):
            self.assertEqual(tree.nearest_neighbor(q), e)

if __name__ == "__main__":
    # Run unit tests
    unittest.main(exit=False)

    # Demo
    demo_points: list[Point] = [(2, 3), (5, 4), (9, 6), (4, 7), (8, 1), (7, 2)]
    tree = KDTree(demo_points)
    query_point: Point = (9, 2)
    nearest = tree.nearest_neighbor(query_point)
    print(f"Nearest neighbor to {query_point} is {nearest}")

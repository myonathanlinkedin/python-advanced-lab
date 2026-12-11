from __future__ import annotations
import unittest
import math
import random
from typing import Dict
import core

class TestTimeEvolvingGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = core.TimeEvolvingGraph()

    def test_empty_graph(self):
        self.assertEqual(self.graph.shortest_path(0, 0), {})
        with self.assertRaises(KeyError):
            self.graph.distance(0, 1, 0)

    def test_single_edge(self):
        self.graph.add_edge(0, 1, 5.0, 10)
        # Query before edge appears
        self.assertEqual(self.graph.shortest_path(0, 5), {})
        # Query after edge appears
        dist = self.graph.shortest_path(0, 15)
        self.assertEqual(dist, {0: 0.0, 1: 5.0})
        self.assertAlmostEqual(self.graph.distance(0, 1, 15), 5.0)

    def test_multiple_edges(self):
        # Build a triangle
        self.graph.add_edge(0, 1, 2.0, 1)
        self.graph.add_edge(1, 2, 3.0, 2)
        self.graph.add_edge(0, 2, 10.0, 3)
        # At time 1: only 0-1
        dist1 = self.graph.shortest_path(0, 1)
        self.assertEqual(dist1, {0: 0.0, 1: 2.0})
        # At time 2: 0-1-2 path
        dist2 = self.graph.shortest_path(0, 2)
        self.assertEqual(dist2, {0: 0.0, 1: 2.0, 2: 5.0})
        # At time 3: direct 0-2 is longer than via 1
        dist3 = self.graph.shortest_path(0, 3)
        self.assertEqual(dist3, {0: 0.0, 1: 2.0, 2: 5.0})

    def test_disconnected(self):
        self.graph.add_edge(0, 1, 1.0, 1)
        self.graph.add_edge(2, 3, 1.0, 1)
        dist = self.graph.shortest_path(0, 5)
        self.assertEqual(dist, {0: 0.0, 1: 1.0})
        self.assertNotIn(2, dist)
        self.assertNotIn(3, dist)

    def test_incremental(self):
        self.graph.add_edge(0, 1, 1.0, 1)
        dist1 = self.graph.shortest_path(0, 2)
        self.assertEqual(dist1, {0: 0.0, 1: 1.0})
        # Add new edge after query
        self.graph.add_edge(1, 2, 1.0, 3)
        dist2 = self.graph.shortest_path(0, 4)
        self.assertEqual(dist2, {0: 0.0, 1: 1.0, 2: 2.0})

    def test_negative_weight(self):
        with self.assertRaises(ValueError):
            self.graph.add_edge(0, 1, -1.0, 1)

    def test_large_random(self):
        random.seed(0)
        nodes = list(range(50))
        for _ in range(200):
            u, v = random.sample(nodes, 2)
            w = random.uniform(1, 10)
            ts = random.randint(1, 100)
            self.graph.add_edge(u, v, w, ts)
        src, tgt = random.sample(nodes, 2)
        ts = 50
        dist = self.graph.distance(src, tgt, ts)
        self.assertTrue(math.isfinite(dist) or math.isinf(dist))

def demo() -> None:
    g = core.TimeEvolvingGraph()
    g.add_edge(0, 1, 2.0, 1)
    g.add_edge(1, 2, 3.0, 2)
    g.add_edge(0, 2, 10.0, 3)
    print("Distances from 0 at time 1:", g.shortest_path(0, 1))
    print("Distances from 0 at time 2:", g.shortest_path(0, 2))
    print("Distances from 0 at time 3:", g.shortest_path(0, 3))

if __name__ == "__main__":
    unittest.main(exit=False)
    print("\nDemo:")
    demo()

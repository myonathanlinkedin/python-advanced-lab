"""
Unit‑test suite and demonstration for the core graph utilities,
the SimpleGNNLayer, and the Weisfeiler‑Lehman refinement.
"""

import unittest
import random
import time
from typing import List

from core import Graph, SimpleGNNLayer, weisfeiler_lehman, sum_aggregate


def _random_permutation(n: int) -> List[int]:
    perm = list(range(n))
    random.shuffle(perm)
    return perm


class TestGraphUtilities(unittest.TestCase):
    def setUp(self) -> None:
        # Triangle graph
        self.tri = Graph(
            adjacency=[[1, 2], [0, 2], [0, 1]],
            features=[[1.0], [2.0], [3.0]]
        )
        # Path of length 3 (4 nodes)
        self.path = Graph(
            adjacency=[[1], [0, 2], [1, 3], [2]],
            features=[[1.0], [1.0], [1.0], [1.0]]
        )

    def test_sum_aggregate_invariance(self):
        agg_original = sum_aggregate(self.tri)
        perm = _random_permutation(self.tri.n)
        permuted = self.tri.permute(perm)
        agg_permuted = sum_aggregate(permuted)

        # Re‑order aggregated results back to original ordering
        inv_perm = [perm.index(i) for i in range(self.tri.n)]
        reordered = [agg_permuted[inv_perm[i]] for i in range(self.tri.n)]

        self.assertEqual(agg_original, reordered)

    def test_gnn_equivariance(self):
        layer = SimpleGNNLayer(in_dim=1, out_dim=1)
        out_original = layer.forward(self.path)
        perm = _random_permutation(self.path.n)
        permuted = self.path.permute(perm)
        out_permuted = layer.forward(permuted)

        # Undo permutation on output features
        inv_perm = [perm.index(i) for i in range(self.path.n)]
        reordered_feats = [out_permuted.features[inv_perm[i]] for i in range(self.path.n)]

        self.assertEqual(out_original.features, reordered_feats)

    def test_wl_distinguishes_triangle_vs_path(self):
        colors_tri = weisfeiler_lehman(self.tri, iterations=3)
        colors_path = weisfeiler_lehman(self.path, iterations=3)

        # Multiset of colors should differ for non‑isomorphic graphs
        self.assertNotEqual(sorted(colors_tri), sorted(colors_path))

    def test_wl_is_invariant_under_permutation(self):
        colors_original = weisfeiler_lehman(self.tri, iterations=2)
        perm = _random_permutation(self.tri.n)
        permuted = self.tri.permute(perm)
        colors_permuted = weisfeiler_lehman(permuted, iterations=2)

        # Re‑order permuted colors back
        inv_perm = [perm.index(i) for i in range(self.tri.n)]
        reordered = [colors_permuted[inv_perm[i]] for i in range(self.tri.n)]

        self.assertEqual(colors_original, reordered)


class Benchmark(unittest.TestCase):
    def test_gnn_speed(self):
        # Build a modest random graph (100 nodes, avg degree ~4)
        n = 100
        adj = [[] for _ in range(n)]
        random.seed(0)
        for i in range(n):
            while len(adj[i]) < 4:
                j = random.randint(0, n - 1)
                if j != i and j not in adj[i]:
                    adj[i].append(j)
                    adj[j].append(i)
        feats = [[float(i % 5)] for i in range(n)]
        g = Graph(adj, feats)

        layer = SimpleGNNLayer(in_dim=1, out_dim=2)
        start = time.perf_counter()
        _ = layer.forward(g)
        elapsed = time.perf_counter() - start
        # Ensure it runs under a reasonable bound (<0.1 s on typical hardware)
        self.assertLess(elapsed, 0.1)


if __name__ == '__main__':
    # Simple demonstration
    demo_graph = Graph(
        adjacency=[[1, 2], [0, 2], [0, 1]],
        features=[[1.0], [2.0], [3.0]]
    )
    print("Original graph:", demo_graph)

    gnn = SimpleGNNLayer(in_dim=1, out_dim=2)
    updated = gnn.forward(demo_graph)
    print("After GNN layer:", updated)

    wl_colors = weisfeiler_lehman(demo_graph, iterations=2)
    print("WL colors after 2 iterations:", wl_colors)

    # Run unit tests
    unittest.main(argv=['first-arg-is-ignored'], exit=False)

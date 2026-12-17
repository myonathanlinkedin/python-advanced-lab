from __future__ import annotations

import math
import random
from typing import Set, Dict

from custom_types import Graph, TreeNode
from engine import (
    low_diameter_decomposition,
    frt_tree_embedding,
    tree_distance,
    _all_pairs_shortest_paths_unweighted,
)

def _assert_cluster_properties(
    graph: Graph,
    clusters: Dict[int, Set[int]],
    beta: float
) -> None:
    """Validate diameter and inter‑cluster edge guarantees."""
    n = len(graph.vertices())
    if n == 0:
        return

    distances = _all_pairs_shortest_paths_unweighted(graph)

    # Diameter bound: O(log n / beta)
    max_allowed = int(math.ceil(2 * math.log2(max(2, n)) / beta)) + 2
    for centre, members in clusters.items():
        diam = max(
            distances[u].get(v, math.inf)
            for u in members
            for v in members
        )
        assert diam <= max_allowed, f"Cluster {centre} diameter {diam} exceeds bound {max_allowed}"

    # Edge‑crossing bound
    crossing = 0
    for u, v in graph.edges():
        if clusters.get(u) != clusters.get(v):
            crossing += 1
    allowed_cross = int(math.ceil(beta * len(graph.edges())) * 1.5)  # slack factor
    assert crossing <= allowed_cross, f"Crossing edges {crossing} exceed allowed {allowed_cross}"


def _assert_tree_embedding_properties(
    graph: Graph,
    tree_nodes: Dict[int, TreeNode],
    leaf_map: Dict[int, int],
    distortion_factor: float = 4.0
) -> None:
    """Check that tree distances dominate graph distances and respect O(log n) distortion."""
    if not graph.vertices():
        return

    distances = _all_pairs_shortest_paths_unweighted(graph)
    n = len(graph.vertices())
    logn = max(1, math.log2(n))

    for u in graph.vertices():
        for v in graph.vertices():
            if u == v:
                continue
            d_graph = distances[u].get(v, math.inf)
            d_tree = tree_distance(tree_nodes, leaf_map, u, v)
            # Tree should never contract distances
            assert d_tree >= d_graph - 1e-9, f"Tree contracted distance for ({u},{v})"
            # Upper bound with O(log n) distortion
            allowed = distortion_factor * logn * d_graph
            assert d_tree <= allowed + 1e-9, f"Tree distortion too high for ({u},{v}): {d_tree} > {allowed}"


def _build_sample_graph() -> Graph:
    """Construct a small but non‑trivial graph for testing."""
    g = Graph()
    edges = [
        (0, 1), (0, 2), (1, 2), (1, 3),
        (2, 4), (3, 4), (3, 5), (4, 5),
        (5, 6), (4, 6), (2, 6)
    ]
    for u, v in edges:
        g.add_edge(u, v)
    return g


def _test_empty_and_singleton() -> None:
    empty = Graph()
    clusters = low_diameter_decomposition(empty, beta=0.5, seed=42)
    assert clusters == {}, "Empty graph should yield no clusters"

    single = Graph()
    single.add_edge(0, 1)  # actually two vertices, one edge
    # Remove the edge to make a singleton vertex set
    single.remove_edge(0, 1)
    clusters = low_diameter_decomposition(single, beta=0.5, seed=42)
    # Each vertex becomes its own cluster
    assert len(clusters) == 2, "Singleton graph should have two one‑vertex clusters"

    tree_nodes, leaf_map = frt_tree_embedding(single, seed=42)
    assert len(leaf_map) == 2, "Leaf map should contain both vertices"
    # Tree distance between distinct vertices should be >0
    d = tree_distance(tree_nodes, leaf_map, 0, 1)
    assert d > 0, "Tree distance between distinct vertices must be positive"


def main() -> None:
    random.seed(0)  # deterministic for any internal randomness

    # Build a sample graph
    G = _build_sample_graph()

    # ---- Low‑Diameter Decomposition ----
    beta = 0.4
    clusters = low_diameter_decomposition(G, beta=beta, seed=12345)
    _assert_cluster_properties(G, clusters, beta)

    # ---- FRT Tree Embedding ----
    tree_nodes, leaf_map = frt_tree_embedding(G, seed=54321)
    _assert_tree_embedding_properties(G, tree_nodes, leaf_map)

    # ---- Edge‑case tests ----
    _test_empty_and_singleton()

    # Demo output (purely for illustration; not part of assertions)
    print("Low‑Diameter Decomposition (beta = {:.2f}):".format(beta))
    for centre, members in clusters.items():
        print(f"  Centre {centre}: {sorted(members)}")
    print("\nFRT Tree Embedding:")
    print(f"  Number of tree nodes (including leaves): {len(tree_nodes)}")
    print(f"  Leaf mapping: {leaf_map}")

if __name__ == "__main__":
    main()

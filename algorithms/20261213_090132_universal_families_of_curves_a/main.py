from __future__ import annotations
import sys
from typing import List
from .types import Surface, Vertex, Curve
from .engine import (
    dijkstra_shortest_path,
    embed_curve,
    universal_families,
)

def _assert_equal(a, b, msg: str = "") -> None:
    if a != b:
        raise AssertionError(f"Assertion failed: {a} != {b}. {msg}")

def _test_dijkstra() -> None:
    # 3x3 torus (wrap both axes)
    torus = Surface(width=3, height=3, wrap_x=True, wrap_y=True)
    src: Vertex = (0, 0)
    dst: Vertex = (2, 2)
    path = dijkstra_shortest_path(torus, src, dst)
    # On a torus the Manhattan distance with wrap is min(1,2) per axis => 2 total
    _assert_equal(len(path) - 1, 2, "Shortest path length on torus should be 2")
    # Verify each step is a valid edge
    for i in range(len(path) - 1):
        _assert_equal(
            path[i + 1] in torus.neighbors(path[i]),
            True,
            f"Step {path[i]} -> {path[i+1]} not adjacent"
        )

def _test_embed_curve() -> None:
    # Simple 2x2 planar grid (no wrap)
    grid = Surface(width=2, height=2, wrap_x=False, wrap_y=False)
    verts: List[Vertex] = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]
    curve = embed_curve(grid, verts)
    _assert_equal(curve.length(), 4, "Square cycle should have length 4")
    # Ensure all edges exist
    for e in curve.edges():
        _assert_equal(grid.edge_exists(e), True, f"Edge {e} missing in grid")

def _test_universal_families() -> None:
    # Torus 2x2
    torus = Surface(width=2, height=2, wrap_x=True, wrap_y=True)
    basis = universal_families(torus, max_cycle_length=6)
    # For a torus we expect at least two independent cycles (horizontal & vertical)
    _assert_equal(len(basis) >= 2, True, "Torus should have at least two basis cycles")
    # Verify that each basis curve is indeed a simple cycle
    for c in basis:
        _assert_equal(c.vertices[0], c.vertices[-1], "Cycle must start and end at same vertex")
        # No repeated interior vertices
        interior = c.vertices[1:-1]
        _assert_equal(len(set(interior)), len(interior), "Cycle has repeated interior vertices")

def _run_all_tests() -> None:
    _test_dijkstra()
    _test_embed_curve()
    _test_universal_families()
    print("All unit tests passed.")

if __name__ == '__main__':
    _run_all_tests()
    # Demo: compute and display a shortest path on a 5x5 torus
    demo_surface = Surface(width=5, height=5, wrap_x=True, wrap_y=True)
    src_demo = (0, 0)
    dst_demo = (3, 4)
    demo_path = dijkstra_shortest_path(demo_surface, src_demo, dst_demo)
    print(f"Demo shortest path from {src_demo} to {dst_demo}: {demo_path}")
    # Demo: show universal family on a 3x3 torus
    demo_basis = universal_families(demo_surface, max_cycle_length=8)
    print("Demo universal family (basis cycles):")
    for idx, cyc in enumerate(demo_basis, 1):
        print(f"  Cycle {idx}: vertices {cyc.vertices}")

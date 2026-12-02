from __future__ import annotations
from typing import List, Dict
from custom_types import Graph, FeatureVector, AdjacencyList
from engine import mat_mul, mat_vec_mul, relu, gcn_forward

def _assert_almost_equal(v1: List[float], v2: List[float], eps: float = 1e-6) -> None:
    assert len(v1) == len(v2), f"Length mismatch {len(v1)} vs {len(v2)}"
    for a, b in zip(v1, v2):
        assert abs(a - b) < eps, f"Values differ: {a} vs {b}"

def test_mat_mul() -> None:
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    expected = [[19, 22], [43, 50]]
    assert mat_mul(A, B) == expected

def test_mat_vec_mul() -> None:
    M = [[2, 0], [0, 3]]
    v = [1, 2]
    expected = [2, 6]
    assert mat_vec_mul(M, v) == expected

def test_relu() -> None:
    x = [-1.0, 0.0, 2.5]
    assert relu(x) == [0.0, 0.0, 2.5]

def test_gcn_on_line_graph() -> None:
    """
    Graph:
        0 -- 1 -- 2
    Initial 1‑dimensional features: f(0)=1, f(1)=2, f(2)=3
    Weight matrix W (1→1) = [[1.0]] (identity)
    After one GCN layer with ReLU, the expected features are:
        node 0: ReLU( (1/√2·1 + 1/2·2) ) = ReLU(0.7071 + 1.0) ≈ 1.7071
        node 1: ReLU( (1/√2·1 + 1/√2·3 + 1/3·2) ) ≈ ReLU(0.7071+1.2247+0.6667) ≈ 2.5985
        node 2: symmetric to node 0 → ≈ 1.7071
    """
    adjacency: AdjacencyList = {
        0: [1],
        1: [0, 2],
        2: [1],
    }
    features: Dict[int, FeatureVector] = {
        0: [1.0],
        1: [2.0],
        2: [3.0],
    }
    graph = Graph(adjacency=adjacency, features=features)
    W = [[1.0]]  # identity weight
    out_graph = gcn_forward(graph, [W])
    out = out_graph.features

    # Expected values computed analytically
    expected_0 = 1.70710678
    expected_1 = 2.59845353
    expected_2 = 1.70710678

    _assert_almost_equal(out[0], [expected_0])
    _assert_almost_equal(out[1], [expected_1])
    _assert_almost_equal(out[2], [expected_2])

def test_isolated_node() -> None:
    """
    Graph with an isolated node 0 and a connected component 1--2.
    Features are 1‑dimensional.
    The isolated node should only receive its self‑loop contribution.
    """
    adjacency: AdjacencyList = {
        0: [],          # isolated
        1: [2],
        2: [1],
    }
    features: Dict[int, FeatureVector] = {
        0: [5.0],
        1: [1.0],
        2: [3.0],
    }
    graph = Graph(adjacency=adjacency, features=features)
    W = [[2.0]]  # simple scaling weight
    out_graph = gcn_forward(graph, [W])
    out = out_graph.features

    # Node 0: only self‑loop weight = 1/1 = 1, transformed = 2*5 =10, ReLU ->10
    _assert_almost_equal(out[0], [10.0])

    # Nodes 1 and 2 form a 2‑node line.
    # deg(1)=1, deg(2)=1, self‑loop weight =1, edge weight =1
    # For node 1: agg = 1* (2*1) + 1* (2*3) = 2 + 6 =8
    # For node 2: agg = 1* (2*3) + 1* (2*1) = 6 + 2 =8
    _assert_almost_equal(out[1], [8.0])
    _assert_almost_equal(out[2], [8.0])

def run_all_tests() -> None:
    test_mat_mul()
    test_mat_vec_mul()
    test_relu()
    test_gcn_on_line_graph()
    test_isolated_node()
    print("All unit tests passed.")

if __name__ == "__main__":
    run_all_tests()
    # Demonstration on a small graph
    demo_adj: AdjacencyList = {
        0: [1, 2],
        1: [0, 2],
        2: [0, 1],
    }
    demo_feat: Dict[int, FeatureVector] = {
        0: [1.0, 0.0],
        1: [0.0, 1.0],
        2: [1.0, 1.0],
    }
    demo_graph = Graph(adjacency=demo_adj, features=demo_feat)
    # Two-layer GCN with fixed weights
    W1 = [[0.5, -0.2], [0.1, 0.3]]   # 2→2
    W2 = [[1.0, 0.0], [0.0, 1.0]]    # identity
    result = gcn_forward(demo_graph, [W1, W2])
    print("Final node features after two GCN layers:")
    for nid in sorted(result.features):
        print(f"Node {nid}: {result.features[nid]}")

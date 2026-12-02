from __future__ import annotations
from typing import List, Dict, Tuple
from custom_types import Graph, NodeId, FeatureVector, AdjacencyList

def mat_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices A (m×k) and B (k×n)."""
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    assert k == k2, f"Incompatible dimensions: {m}×{k} cannot multiply {k2}×{n}"
    result: List[List[float]] = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k):
                s += A[i][p] * B[p][j]
            result[i][j] = s
    return result


def mat_vec_mul(M: List[List[float]], v: List[float]) -> List[float]:
    """Multiply matrix M (m×k) with vector v (k). Returns vector of length m."""
    m, k = len(M), len(M[0])
    assert k == len(v), f"Incompatible dimensions: {m}×{k} cannot multiply vector of length {len(v)}"
    return [sum(M[i][p] * v[p] for p in range(k)) for i in range(m)]


def relu(x: List[float]) -> List[float]:
    """Element‑wise ReLU."""
    return [max(0.0, xi) for xi in x]


def degree_normalized_weights(adjacency: AdjacencyList) -> Dict[NodeId, Dict[NodeId, float]]:
    """
    Compute symmetric degree‑normalized edge weights.
    For each edge (i, j) we assign weight 1 / sqrt(deg(i) * deg(j)).
    Self‑loops are added with weight 1 / deg(i).
    Returns a nested dict: weight[i][j] = normalized weight.
    """
    deg: Dict[NodeId, int] = {node: len(neigh) for node, neigh in adjacency.items()}
    # Ensure isolated nodes have degree 1 for self‑loop handling
    for node in adjacency:
        if deg[node] == 0:
            deg[node] = 1

    weight: Dict[NodeId, Dict[NodeId, float]] = {}
    for i, neigh in adjacency.items():
        weight[i] = {}
        # self‑loop
        weight[i][i] = 1.0 / deg[i]
        for j in neigh:
            w = 1.0 / (deg[i] ** 0.5 * deg[j] ** 0.5)
            weight[i][j] = w
    return weight


def gcn_layer(graph: Graph, weight_matrix: List[List[float]]) -> Dict[NodeId, FeatureVector]:
    """
    Perform a single Graph Convolutional Network (GCN) layer.
    - weight_matrix: learnable linear transformation (input_dim × output_dim).
    Returns a new feature mapping.
    """
    norm_weights = degree_normalized_weights(graph.adjacency)
    new_features: Dict[NodeId, FeatureVector] = {}

    for i in graph.node_ids():
        agg: List[float] = [0.0] * len(weight_matrix[0])  # output_dim sized zero vector
        for j, w_ij in norm_weights[i].items():
            transformed = mat_vec_mul(weight_matrix, graph.features[j])  # shape: output_dim
            agg = [agg[d] + w_ij * transformed[d] for d in range(len(agg))]
        new_features[i] = relu(agg)
    return new_features


def gcn_forward(graph: Graph, weight_matrices: List[List[List[float]]]) -> Graph:
    """
    Apply a sequence of GCN layers to the input graph.
    Returns a new Graph instance with updated features after the final layer.
    """
    current_features = graph.features
    for W in weight_matrices:
        intermediate = Graph(adjacency=graph.adjacency, features=current_features)
        current_features = gcn_layer(intermediate, W)
    return Graph(adjacency=graph.adjacency, features=current_features)

"""
Core implementation for simple graph structures, a permutation‑equivariant GNN layer,
and the 1‑dimensional Weisfeiler‑Lehman (WL) color refinement algorithm.
All operations use only the Python standard library.
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Callable
import itertools
import math
import copy


Number = float


def _dot(u: List[Number], v: List[Number]) -> Number:
    """Dot product of two equal‑length vectors."""
    return sum(a * b for a, b in zip(u, v))


def _mat_vec_mul(mat: List[List[Number]], vec: List[Number]) -> List[Number]:
    """Matrix‑vector multiplication."""
    return [_dot(row, vec) for row in mat]


def _relu(x: Number) -> Number:
    return x if x > 0 else 0.0


class Graph:
    """
    Undirected simple graph with optional node features.
    Nodes are identified by integer indices 0 .. n‑1.
    """

    def __init__(self, adjacency: List[List[int]], features: List[List[Number]] | None = None):
        self.n = len(adjacency)
        self.adj = [list(sorted(set(neigh))) for neigh in adjacency]  # ensure deterministic order
        if features is None:
            self.features = [[0.0] for _ in range(self.n)]
        else:
            if len(features) != self.n:
                raise ValueError("Feature list length must match number of nodes.")
            self.features = [list(map(float, f)) for f in features]

    def copy(self) -> "Graph":
        return Graph(copy.deepcopy(self.adj), copy.deepcopy(self.features))

    def permute(self, perm: List[int]) -> "Graph":
        """
        Return a new Graph whose node ordering follows the permutation `perm`.
        `perm` must be a bijection of range(self.n).
        """
        if sorted(perm) != list(range(self.n)):
            raise ValueError("Permutation must be a rearrangement of 0..n-1.")
        # permute adjacency
        new_adj = [[] for _ in range(self.n)]
        for old_i, new_i in enumerate(perm):
            new_adj[new_i] = [perm[old_j] for old_j in self.adj[old_i]]
        # permute features
        new_feat = [self.features[old_i][:] for old_i in perm]
        return Graph(new_adj, new_feat)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Graph):
            return False
        return self.adj == other.adj and self.features == other.features

    def __repr__(self) -> str:
        return f"Graph(n={self.n}, adj={self.adj}, features={self.features})"


def sum_aggregate(graph: Graph) -> List[List[Number]]:
    """
    For each node i, compute the element‑wise sum of neighbor features.
    Returns a list of aggregated vectors, one per node.
    This operation is permutation‑invariant.
    """
    agg: List[List[Number]] = []
    for i in range(graph.n):
        dim = len(graph.features[i])
        summed = [0.0] * dim
        for j in graph.adj[i]:
            for d in range(dim):
                summed[d] += graph.features[j][d]
        agg.append(summed)
    return agg


class SimpleGNNLayer:
    """
    A single message‑passing layer:
        h_i' = ReLU( W * (h_i + sum_{j∈N(i)} h_j) + b )
    The layer is permutation‑equivariant.
    """

    def __init__(self, in_dim: int, out_dim: int,
                 weight: List[List[Number]] | None = None,
                 bias: List[Number] | None = None,
                 activation: Callable[[Number], Number] = _relu):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.activation = activation

        if weight is None:
            # simple deterministic initialization: identity padded/truncated
            self.weight = [[1.0 if i == j else 0.0 for j in range(in_dim)] for i in range(out_dim)]
        else:
            if len(weight) != out_dim or any(len(row) != in_dim for row in weight):
                raise ValueError("Weight matrix dimensions must be out_dim × in_dim.")
            self.weight = [[float(v) for v in row] for row in weight]

        if bias is None:
            self.bias = [0.0] * out_dim
        else:
            if len(bias) != out_dim:
                raise ValueError("Bias length must equal out_dim.")
            self.bias = [float(b) for b in bias]

    def forward(self, graph: Graph) -> Graph:
        agg = sum_aggregate(graph)
        new_features: List[List[Number]] = []
        for i in range(graph.n):
            combined = [graph.features[i][d] + agg[i][d] for d in range(self.in_dim)]
            transformed = _mat_vec_mul(self.weight, combined)
            updated = [self.activation(transformed[d] + self.bias[d]) for d in range(self.out_dim)]
            new_features.append(updated)
        return Graph(graph.adj, new_features)


def weisfeiler_lehman(graph: Graph, iterations: int = 3) -> List[Tuple]:
    """
    Perform 1‑WL (color refinement) on the graph.
    Returns a list of node colors (hashable tuples) after the final iteration.
    The initial color is the degree of the node.
    """
    # Initial coloring: degree (as a tuple to keep hashability)
    colors: List[Tuple] = [(len(graph.adj[i]),) for i in range(graph.n)]

    for _ in range(iterations):
        new_colors: List[Tuple] = []
        for i in range(graph.n):
            neighbor_colors = sorted(colors[j] for j in graph.adj[i])
            # New color is a tuple of (old color, multiset of neighbor colors)
            new_colors.append((colors[i], tuple(neighbor_colors)))
        # Relabel to canonical integers to keep size bounded
        label_map: Dict[Tuple, int] = {}
        for col in new_colors:
            if col not in label_map:
                label_map[col] = len(label_map)
        colors = [ (label_map[col],) for col in new_colors ]
    return colors

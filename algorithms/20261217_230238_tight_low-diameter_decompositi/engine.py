from __future__ import annotations

import math
import random
import heapq
from collections import deque
from typing import Dict, Set, List, Tuple, Callable

from custom_types import Graph, TreeNode


def _all_pairs_shortest_paths_unweighted(graph: Graph) -> Dict[int, Dict[int, int]]:
    """
    Compute exact unweighted shortest‑path distances for every vertex pair.
    Returns a dict: distances[u][v] = distance(u, v).
    """
    distances: Dict[int, Dict[int, int]] = {}
    for src in graph.vertices():
        dist: Dict[int, int] = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for w in graph.adjacency.get(u, []):
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        distances[src] = dist
    return distances


def low_diameter_decomposition(
    graph: Graph,
    beta: float,
    seed: int = 0
) -> Dict[int, Set[int]]:
    """
    Compute a low‑diameter decomposition (LDD) of an unweighted graph.
    The algorithm follows the classic random‑shift technique.
    Parameters
    ----------
    graph : Graph
        Input undirected graph.
    beta : float
        Desired inter‑cluster edge fraction (0 < beta < 1).
    seed : int
        Random seed for reproducibility.
    Returns
    -------
    clusters : dict[int, set[int]]
        Mapping from cluster centre vertex to the set of vertices belonging to that cluster.
    Guarantees (with high probability)
    - Each cluster has diameter O(log n / beta).
    - At most beta·|E| edges cross between clusters.
    """
    if not (0 < beta < 1):
        raise ValueError("beta must be in (0,1)")

    n = len(graph.vertices())
    if n == 0:
        return {}

    rnd = random.Random(seed)

    # Random shift δ_v ~ Exp(beta). Using inverse transform: δ = -ln(1-U)/beta
    delta: Dict[int, float] = {}
    for v in graph.vertices():
        u = rnd.random()
        delta[v] = -math.log(1.0 - u) / beta

    # Multi‑source Dijkstra (here BFS because unit weights) with shifted start times.
    # Heap entries: (effective_distance, centre, vertex)
    heap: List[Tuple[float, int, int]] = []
    for v in graph.vertices():
        heapq.heappush(heap, (delta[v], v, v))

    label: Dict[int, int] = {}          # vertex -> centre
    dist_to_centre: Dict[int, int] = {}  # vertex -> graph distance to its centre

    while heap:
        eff_dist, centre, u = heapq.heappop(heap)
        if u in label:
            continue
        label[u] = centre
        # Graph distance = eff_dist - delta[centre] (since each edge adds 1)
        dist_to_centre[u] = int(round(eff_dist - delta[centre]))
        for w in graph.adjacency.get(u, []):
            if w not in label:
                heapq.heappush(heap, (eff_dist + 1.0, centre, w))

    # Build clusters
    clusters: Dict[int, Set[int]] = {}
    for v, c in label.items():
        clusters.setdefault(c, set()).add(v)

    return clusters


def _cluster_diameter(
    cluster: Set[int],
    distances: Dict[int, Dict[int, int]]
) -> int:
    """Return the maximum distance between any two vertices in the cluster."""
    max_d = 0
    for u in cluster:
        du = distances[u]
        for v in cluster:
            if v in du:
                max_d = max(max_d, du[v])
    return max_d


def frt_tree_embedding(
    graph: Graph,
    seed: int = 0
) -> Tuple[Dict[int, TreeNode], Dict[int, int]]:
    """
    Compute a probabilistic tree embedding of an unweighted graph using the
    Fakcharoenphol‑Rao‑Talwar (FRT) algorithm.
    Returns
    -------
    tree_nodes : dict[int, TreeNode]
        Mapping from internal node id to TreeNode objects (including leaves).
    leaf_map : dict[int, int]
        Mapping from original vertex id to the leaf TreeNode id that represents it.
    The resulting tree is a rooted weighted tree; distances in the tree
    dominate original graph distances and incur at most O(log n) distortion.
    """
    if not graph.vertices():
        return {}, {}

    rnd = random.Random(seed)

    # Pre‑compute all‑pairs distances (needed for the recursive partitioning)
    distances = _all_pairs_shortest_paths_unweighted(graph)

    # Determine the maximum distance to set the recursion depth.
    max_dist = max(
        d
        for src in distances
        for d in distances[src].values()
    )
    max_level = max_dist.bit_length()  # ceil(log2(max_dist))

    # Global counters for node ids
    next_node_id = 0
    tree_nodes: Dict[int, TreeNode] = {}
    leaf_map: Dict[int, int] = {}

    def _new_node(parent: Optional[int], weight: float, members: Set[int]) -> int:
        nonlocal next_node_id
        nid = next_node_id
        next_node_id += 1
        tree_nodes[nid] = TreeNode(
            node_id=nid,
            parent=parent,
            weight_to_parent=weight,
            members=set(members),
            children=set()
        )
        if parent is not None:
            tree_nodes[parent].children.add(nid)
        return nid

    # Recursive partitioning function
    def _partition(vertices: Set[int], level: int, parent_id: Optional[int]) -> int:
        """
        Partition the given vertex set at the specified level.
        Returns the node id of the cluster representing this recursion level.
        """
        if level < 0 or len(vertices) <= 1:
            # Create a leaf node for each remaining vertex
            leaf_ids = []
            for v in vertices:
                leaf_id = _new_node(parent_id, 0.0, {v})
                leaf_map[v] = leaf_id
                leaf_ids.append(leaf_id)
            # If there is more than one leaf, create a dummy internal node to group them
            if len(leaf_ids) == 1:
                return leaf_ids[0]
            else:
                internal_id = _new_node(parent_id, 0.0, set())
                for lid in leaf_ids:
                    tree_nodes[lid].parent = internal_id
                    tree_nodes[internal_id].children.add(lid)
                return internal_id

        radius = 2 ** level
        # Random shift in [0, radius)
        shift = rnd.uniform(0, radius)

        # Partition vertices using the shifted ball method.
        unassigned = set(vertices)
        cluster_centers: List[int] = []
        clusters: List[Set[int]] = []

        while unassigned:
            c = unassigned.pop()
            cluster = {c}
            # Gather all vertices within distance <= shift + radius from c
            for v in list(unassigned):
                if distances[c].get(v, math.inf) <= shift + radius:
                    cluster.add(v)
                    unassigned.remove(v)
            clusters.append(cluster)
            cluster_centers.append(c)

        # Create a node for this level and recurse on each sub‑cluster
        node_id = _new_node(parent_id, float(radius), set())
        for cl in clusters:
            child_id = _partition(cl, level - 1, node_id)
            # Ensure the child is linked (already linked by _new_node)
            pass
        return node_id

    # Start recursion from the full vertex set
    root_id = _partition(set(graph.vertices()), max_level, None)
    # Ensure root has parent = None and weight 0
    tree_nodes[root_id].parent = None
    tree_nodes[root_id].weight_to_parent = 0.0

    return tree_nodes, leaf_map


def tree_distance(
    tree_nodes: Dict[int, TreeNode],
    leaf_map: Dict[int, int],
    u: int,
    v: int
) -> float:
    """
    Compute the distance between two original vertices using the tree produced
    by `frt_tree_embedding`. The algorithm walks from each leaf to the root,
    records the path, and finds the lowest common ancestor.
    """
    if u not in leaf_map or v not in leaf_map:
        raise ValueError("Both vertices must exist in the leaf map.")

    # Build ancestor chains (node_id -> cumulative distance to that node)
    def _ancestors(node_id: int) -> List[Tuple[int, float]]:
        chain: List[Tuple[int, float]] = []
        cur = node_id
        cum = 0.0
        while cur is not None:
            chain.append((cur, cum))
            parent = tree_nodes[cur].parent
            if parent is None:
                break
            cum += tree_nodes[cur].weight_to_parent
            cur = parent
        return chain

    anc_u = _ancestors(leaf_map[u])
    anc_v = _ancestors(leaf_map[v])

    # Convert to dict for fast lookup
    anc_u_dict = {nid: dist for nid, dist in anc_u}
    anc_v_dict = {nid: dist for nid, dist in anc_v}

    # Find LCA (first common node when walking up from u)
    lca = None
    dist_u_to_lca = dist_v_to_lca = 0.0
    for nid, du in anc_u:
        if nid in anc_v_dict:
            lca = nid
            dist_u_to_lca = du
            dist_v_to_lca = anc_v_dict[nid]
            break

    if lca is None:
        raise RuntimeError("Tree is malformed; no common ancestor found.")

    return dist_u_to_lca + dist_v_to_lca

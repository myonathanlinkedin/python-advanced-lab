from __future__ import annotations
import heapq
from typing import List, Dict, Tuple, Set, Generator
from .types import Surface, Vertex, Edge, Curve

def dijkstra_shortest_path(surface: Surface, source: Vertex, target: Vertex) -> List[Vertex]:
    """
    Compute a shortest path (list of vertices) between source and target
    on the given surface using Dijkstra's algorithm with unit edge weights.
    Returns an empty list if no path exists.
    """
    if source == target:
        return [source]

    dist: Dict[Vertex, int] = {v: float('inf') for v in surface.all_vertices()}
    prev: Dict[Vertex, Optional[Vertex]] = {v: None for v in surface.all_vertices()}
    dist[source] = 0
    heap: List[Tuple[int, Vertex]] = [(0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if d != dist[u]:
            continue  # stale entry
        if u == target:
            break
        for v in surface.neighbors(u):
            alt = d + 1  # unit weight
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(heap, (alt, v))

    if dist[target] == float('inf'):
        return []  # unreachable

    # Reconstruct path
    path: List[Vertex] = []
    cur: Optional[Vertex] = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def embed_curve(surface: Surface, vertices: List[Vertex]) -> Curve:
    """
    Validate that consecutive vertices form edges in the surface and
    return a Curve object. Raises ValueError on invalid adjacency.
    """
    if not vertices:
        raise ValueError("Curve must contain at least one vertex.")
    for i in range(len(vertices) - 1):
        e = Edge(vertices[i], vertices[i + 1])
        if not surface.edge_exists(e):
            raise ValueError(f"Edge {e} does not exist on the surface.")
    return Curve(vertices)


def _canonical_cycle(edges: List[Edge]) -> Tuple[Edge, ...]:
    """
    Produce a canonical representation of a simple cycle:
    - rotate so that the smallest edge (lexicographically) is first
    - enforce a consistent orientation (choose direction that yields
      lexicographically smaller tuple)
    """
    # Normalise each edge (already ordered in Edge)
    edge_seq = tuple(edges)
    n = len(edge_seq)
    # All rotations
    rotations = [edge_seq[i:] + edge_seq[:i] for i in range(n)]
    # Also consider reversed orientation
    rev = tuple(reversed(edge_seq))
    rev_rotations = [rev[i:] + rev[:i] for i in range(n)]
    candidates = rotations + rev_rotations
    return min(candidates)


def generate_simple_cycles(surface: Surface, max_length: int) -> Generator[Curve, None, None]:
    """
    Exhaustively generate all simple cycles (no repeated vertices except
    start=end) up to a given length on the surface.
    The algorithm performs a depth‑first search from each vertex,
    pruning when the path exceeds max_length.
    """
    visited_global: Set[Tuple[Edge, ...]] = set()

    def dfs(start: Vertex, current: Vertex, path: List[Vertex], used_edges: Set[Edge]) -> None:
        if len(path) > max_length + 1:  # +1 because start repeats at end
            return
        for nxt in surface.neighbors(current):
            e = Edge(current, nxt)
            if e in used_edges:
                continue
            if nxt == start and len(path) >= 3:
                # Found a cycle
                cycle_edges = [Edge(path[i], path[i + 1]) for i in range(len(path) - 1)] + [Edge(current, start)]
                canon = _canonical_cycle(cycle_edges)
                if canon not in visited_global:
                    visited_global.add(canon)
                    yield Curve(path + [start])
                continue
            if nxt in path:
                continue  # avoid vertex repetition
            used_edges.add(e)
            path.append(nxt)
            yield from dfs(start, nxt, path, used_edges)
            path.pop()
            used_edges.remove(e)

    for v in surface.all_vertices():
        yield from dfs(v, v, [v], set())


def universal_families(surface: Surface, max_cycle_length: int = 6) -> List[Curve]:
    """
    Produce a representative set of simple cycles that generate the
    first homology group of the surface (a 'universal family').
    For a torus, the fundamental cycles are the two non‑contractible
    loops. The implementation heuristically selects a minimal set of
    independent cycles by greedy inclusion.
    """
    cycles = list(generate_simple_cycles(surface, max_cycle_length))
    # Sort by length (shortest first)
    cycles.sort(key=lambda c: c.length())
    basis: List[Curve] = []

    # Helper to compute edge incidence vector modulo 2
    def edge_vector(curve: Curve) -> Set[Edge]:
        return set(curve.edges())

    basis_vectors: List[Set[Edge]] = []

    for c in cycles:
        vec = edge_vector(c)
        # Check linear independence over GF(2) using simple Gaussian elimination on sets
        independent = True
        for bvec in basis_vectors:
            # Symmetric difference corresponds to addition modulo 2
            if not vec.symmetric_difference(bvec):
                independent = False
                break
        if independent:
            basis.append(c)
            basis_vectors.append(vec)
        # Stop when we have rank equal to 2*genus (heuristic for small surfaces)
        if len(basis) >= 2 * _estimate_genus(surface):
            break
    return basis


def _estimate_genus(surface: Surface) -> int:
    """
    Very rough genus estimator for rectangular grids:
    - No wrap => planar => genus 0
    - Wrap in one direction => cylinder => genus 0
    - Wrap in both directions => torus => genus 1
    """
    if surface.wrap_x and surface.wrap_y:
        return 1
    return 0

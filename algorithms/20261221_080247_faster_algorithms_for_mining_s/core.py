from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import heapq

@dataclass(frozen=True)
class Edge:
    u: int
    v: int
    weight: float
    timestamp: int

class Graph:
    def __init__(self) -> None:
        self.adj: Dict[int, Dict[int, float]] = {}

    def add_edge(self, u: int, v: int, weight: float) -> None:
        if u not in self.adj:
            self.adj[u] = {}
        if v not in self.adj:
            self.adj[v] = {}
        self.adj[u][v] = weight
        self.adj[v][u] = weight

    def remove_edge(self, u: int, v: int) -> None:
        if u in self.adj and v in self.adj[u]:
            del self.adj[u][v]
        if v in self.adj and u in self.adj[v]:
            del self.adj[v][u]

    def dijkstra(self, source: int) -> Dict[int, float]:
        dist: Dict[int, float] = {}
        visited: set[int] = set()
        heap: List[Tuple[float, int]] = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if u in visited:
                continue
            visited.add(u)
            dist[u] = d
            for v, w in self.adj.get(u, {}).items():
                if v not in visited:
                    heapq.heappush(heap, (d + w, v))
        return dist

def process_events(events: List[Tuple[int, str, int, int, Optional[float]]],
                   source: int) -> List[Tuple[int, Dict[int, float]]]:
    graph = Graph()
    results: List[Tuple[int, Dict[int, float]]] = []
    for time, action, u, v, w in sorted(events, key=lambda e: e[0]):
        if action == 'add':
            if w is None:
                raise ValueError(f"Add event requires weight at time {time}")
            graph.add_edge(u, v, w)
        elif action == 'remove':
            graph.remove_edge(u, v)
        else:
            raise ValueError(f"Unknown action {action} at time {time}")
        dist = graph.dijkstra(source)
        results.append((time, dist))
    return results

from __future__ import annotations
import unittest
from typing import List, Tuple, Dict, Optional
from core import process_events

class TestTimeEvolvingGraph(unittest.TestCase):
    def test_empty_graph(self):
        events: List[Tuple[int, str, int, int, Optional[float]]] = []
        res = process_events(events, 0)
        self.assertEqual(res, [])

    def test_single_node(self):
        events = [(1, 'add', 0, 0, 0.0)]
        res = process_events(events, 0)
        self.assertEqual(res, [(1, {0: 0.0})])

    def test_add_edges(self):
        events = [
            (1, 'add', 0, 1, 5.0),
            (2, 'add', 1, 2, 3.0),
            (3, 'add', 0, 2, 10.0)
        ]
        res = process_events(events, 0)
        expected = [
            (1, {0: 0.0, 1: 5.0}),
            (2, {0: 0.0, 1: 5.0, 2: 8.0}),
            (3, {0: 0.0, 1: 5.0, 2: 8.0})
        ]
        self.assertEqual(res, expected)

    def test_remove_edge(self):
        events = [
            (1, 'add', 0, 1, 5.0),
            (2, 'add', 1, 2, 3.0),
            (3, 'remove', 0, 1, None),
            (4, 'add', 0, 2, 2.0)
        ]
        res = process_events(events, 0)
        expected = [
            (1, {0: 0.0, 1: 5.0}),
            (2, {0: 0.0, 1: 5.0, 2: 8.0}),
            (3, {0: 0.0}),
            (4, {0: 0.0, 2: 2.0})
        ]
        self.assertEqual(res, expected)

    def test_multiple_edges_same_pair(self):
        events = [
            (1, 'add', 0, 1, 5.0),
            (2, 'add', 0, 1, 2.0),  # overwrite with smaller weight
            (3, 'remove', 0, 1, None)
        ]
        res = process_events(events, 0)
        expected = [
            (1, {0: 0.0, 1: 5.0}),
            (2, {0: 0.0, 1: 2.0}),
            (3, {0: 0.0})
        ]
        self.assertEqual(res, expected)

if __name__ == '__main__':
    unittest.main()

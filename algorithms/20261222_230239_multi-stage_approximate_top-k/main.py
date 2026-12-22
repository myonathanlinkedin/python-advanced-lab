import random
import unittest
from typing import List, Tuple

from .engine import multi_stage_top_k


class TestMultiStageTopK(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(0)  # deterministic for reproducibility

    def _reference_top_k(self, data: List[float], k: int) -> List[Tuple[int, float]]:
        """Exact top‑k using heapq.nlargest for verification."""
        import heapq
        if k <= 0:
            return []
        if k >= len(data):
            sorted_all = sorted(((i, v) for i, v in enumerate(data)),
                                key=lambda iv: iv[1],
                                reverse=True)
            return sorted_all
        top = heapq.nlargest(k, enumerate(data), key=lambda iv: iv[1])
        return top

    def test_basic_correctness(self):
        data = [3.2, 7.1, 5.5, 2.0, 9.8, 1.1]
        k = 3
        result = multi_stage_top_k(data, k, vector_width=4)
        expected = self._reference_top_k(data, k)
        self.assertEqual(result, expected)

    def test_random_vectors(self):
        for n in [10, 50, 200, 1024]:
            data = [random.random() for _ in range(n)]
            for k in [0, 1, 5, min(10, n), n]:
                with self.subTest(n=n, k=k):
                    result = multi_stage_top_k(data, k, vector_width=32)
                    expected = self._reference_top_k(data, k)
                    self.assertEqual(result, expected)

    def test_duplicate_values(self):
        data = [5.0, 1.2, 5.0, 3.3, 5.0]
        k = 2
        result = multi_stage_top_k(data, k, vector_width=2)
        expected = self._reference_top_k(data, k)
        self.assertEqual(result, expected)

    def test_k_greater_than_length(self):
        data = [0.1, 0.2, 0.3]
        k = 10
        result = multi_stage_top_k(data, k, vector_width=8)
        expected = self._reference_top_k(data, k)
        self.assertEqual(result, expected)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            multi_stage_top_k([1, 2, 3], -1)
        with self.assertRaises(ValueError):
            multi_stage_top_k([1, 2, 3], 2, vector_width=0)

    def test_empty_input(self):
        self.assertEqual(multi_stage_top_k([], 5), [])


if __name__ == '__main__':
    # Run unit tests
    unittest.main()

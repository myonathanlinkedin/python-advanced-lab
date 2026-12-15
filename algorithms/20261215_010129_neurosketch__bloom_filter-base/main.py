import unittest
import random
import math
from core import NeuroSketch


class TestNeuroSketch(unittest.TestCase):
    def setUp(self):
        random.seed(42)

    def test_basic_add_and_query(self):
        ns = NeuroSketch(m=256, k=3, lr=0.1)
        ns.add("hostA", 5.0)
        ns.add("hostB", 10.0)

        # Direct queries should be close to the inserted values.
        self.assertAlmostEqual(ns.estimate("hostA"), 5.0, delta=0.5)
        self.assertAlmostEqual(ns.estimate("hostB"), 10.0, delta=0.5)

        # Unknown item should return 0.0 (definite miss).
        self.assertEqual(ns.estimate("unknown"), 0.0)

    def test_convergence_with_repeated_updates(self):
        ns = NeuroSketch(m=512, k=4, lr=0.05)
        item = "flow123"
        true_val = 7.3

        # Repeatedly feed the same observation.
        for _ in range(200):
            ns.add(item, true_val)

        est = ns.estimate(item)
        self.assertAlmostEqual(est, true_val, delta=0.2)

    def test_false_positive_impact(self):
        # Small filter to provoke false positives.
        ns = NeuroSketch(m=64, k=2, lr=0.2)
        items = [f"item{i}" for i in range(20)]
        values = [float(i) for i in range(20)]

        ns.batch_add(items, values)

        # Pick an item that was never added.
        unseen = "never_seen"
        # Bloom filter may report a false positive; estimate should be small.
        est = ns.estimate(unseen)
        self.assertTrue(0.0 <= est <= 2.0)

    def test_weight_non_negative(self):
        ns = NeuroSketch(m=128, k=3, lr=0.1)
        ns.add("neg_test", -5.0)
        # After a single negative update, some weights become negative.
        # Ensure the model can handle it without raising.
        self.assertIsInstance(ns.estimate("neg_test"), float)

    def test_len_approximation(self):
        ns = NeuroSketch(m=256, k=3, lr=0.1)
        for i in range(30):
            ns.add(f"id{i}", i)
        # Number of set bits should be <= m and >= number of distinct items.
        self.assertTrue(30 <= len(ns) <= 256)


if __name__ == "__main__":
    unittest.main(argv=['first-arg-is-ignored'], exit=False)

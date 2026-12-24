import unittest
import random
from typing import List
from core import NeuroSketch


class TestNeuroSketch(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(42)

    def test_basic_bloom_behavior(self) -> None:
        sketch = NeuroSketch(bf_size=256, bf_hashes=3, hidden_size=4, learning_rate=0.05)
        items = [f"flow{i}" for i in range(20)]
        for i, it in enumerate(items):
            sketch.add(it, true_count=i + 1)

        # Raw Bloom estimate should never be less than true count
        for i, it in enumerate(items):
            raw = sketch.bloom.estimate(it)
            self.assertGreaterEqual(raw, i + 1)

    def test_neural_correction_improves_accuracy(self) -> None:
        sketch = NeuroSketch(bf_size=512, bf_hashes=4, hidden_size=6, learning_rate=0.02)

        # Training phase: 200 distinct items with random true counts
        train_items = [f"train{i}" for i in range(200)]
        true_counts = {}
        for it in train_items:
            cnt = random.randint(1, 50)
            true_counts[it] = cnt
            sketch.add(it, true_count=cnt)

        # Evaluation phase: 50 new items (unseen) with known counts
        test_items = [f"test{i}" for i in range(50)]
        errors_raw: List[float] = []
        errors_corr: List[float] = []
        for it in test_items:
            cnt = random.randint(1, 50)
            # Insert only into Bloom filter (no NN training)
            sketch.bloom.add(it, cnt)
            raw_est = sketch.bloom.estimate(it)
            corr_est = sketch.estimate(it)
            errors_raw.append(abs(raw_est - cnt))
            errors_corr.append(abs(corr_est - cnt))

        avg_raw = sum(errors_raw) / len(errors_raw)
        avg_corr = sum(errors_corr) / len(errors_corr)
        # The corrected estimate should be statistically closer to true count
        self.assertLess(avg_corr, avg_raw)

    def test_edge_cases(self) -> None:
        sketch = NeuroSketch(bf_size=128, bf_hashes=2, hidden_size=3, learning_rate=0.1)

        # Adding zero count should be a no‑op but not raise
        sketch.add("zero", true_count=0)
        self.assertEqual(sketch.bloom.estimate("zero"), 0)

        # Very large count
        large = 10_000
        sketch.add("big", true_count=large)
        self.assertGreaterEqual(sketch.bloom.estimate("big"), large)

        # Re‑adding same item accumulates counts
        sketch.add("big", true_count=5)
        self.assertGreaterEqual(sketch.bloom.estimate("big"), large + 5)

    def test_deterministic_behavior(self) -> None:
        # Two sketches with identical seeds should behave identically
        s1 = NeuroSketch(bf_size=256, bf_hashes=3, hidden_size=5, learning_rate=0.03)
        s2 = NeuroSketch(bf_size=256, bf_hashes=3, hidden_size=5, learning_rate=0.03)

        items = ["a", "b", "c"]
        counts = [7, 3, 12]
        for it, cnt in zip(items, counts):
            s1.add(it, cnt)
            s2.add(it, cnt)

        for it in items:
            self.assertAlmostEqual(s1.estimate(it), s2.estimate(it), places=5)


def demo() -> None:
    """Simple demonstration of NeuroSketch on synthetic traffic."""
    sketch = NeuroSketch(bf_size=1024, bf_hashes=5, hidden_size=8, learning_rate=0.01)
    # Simulate 1000 flows with Zipf‑like distribution
    flows = [f"flow{random.randint(1, 500)}" for _ in range(1000)]
    true_counter = {}
    for f in flows:
        true_counter[f] = true_counter.get(f, 0) + 1
        sketch.add(f, true_count=1)

    # Pick 10 random flows to query
    sample = random.sample(list(true_counter.keys()), 10)
    print("Flow\tTrue\tRawBloom\tCorrected")
    for f in sample:
        raw = sketch.bloom.estimate(f)
        corr = sketch.estimate(f)
        print(f"{f}\t{true_counter[f]}\t{raw}\t{corr:.2f}")


if __name__ == "__main__":
    # Run unit tests
    unittest.main(exit=False)

    # Run demo
    print("\n--- Demo ---")
    demo()

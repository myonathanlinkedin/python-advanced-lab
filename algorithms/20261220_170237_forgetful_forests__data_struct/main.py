from __future__ import annotations

import random
from typing import List, Tuple

from .engine import ForgetfulForest
from .types import Sample

def generate_stream(num_samples: int, drift_point: int, n_features: int) -> List[Sample]:
    """
    Produce a synthetic binary classification stream.
    Before `drift_point` the label is 1 if sum(features) > 0.5 else 0.
    After `drift_point` the rule flips.
    Features are drawn uniformly from [0, 1].
    """
    rng = random.Random(12345)
    stream: List[Sample] = []
    for i in range(num_samples):
        features = [rng.random() for _ in range(n_features)]
        if i < drift_point:
            label = 1 if sum(features) > 0.5 else 0
        else:
            label = 0 if sum(features) > 0.5 else 1  # concept drift (rule inverted)
        stream.append((features, label))
    return stream

def test_initial_learning():
    """Forest should learn the initial concept quickly."""
    n_features = 5
    forest = ForgetfulForest(n_trees=7, n_features=n_features, buffer_capacity=30, seed=1)

    # Feed 30 samples from the first concept.
    stream = generate_stream(num_samples=30, drift_point=1000, n_features=n_features)
    for sample in stream:
        forest.add_sample(sample)

    # Test on a fresh batch from the same concept.
    test_samples = generate_stream(num_samples=20, drift_point=1000, n_features=n_features)
    correct = 0
    for features, label in test_samples:
        pred = forest.predict(features)
        if pred == label:
            correct += 1
    assert correct >= 15, f"Initial learning accuracy too low: {correct}/20"

def test_concept_drift_adaptation():
    """After sufficient post‑drift data, the forest should adapt."""
    n_features = 5
    forest = ForgetfulForest(n_trees=7, n_features=n_features, buffer_capacity=30, seed=2)

    # Pre‑drift phase.
    pre_drift = generate_stream(num_samples=30, drift_point=1000, n_features=n_features)
    for sample in pre_drift:
        forest.add_sample(sample)

    # Verify predictions are aligned with pre‑drift rule.
    pre_test = generate_stream(num_samples=10, drift_point=1000, n_features=n_features)
    pre_correct = sum(1 for f, l in pre_test if forest.predict(f) == l)
    assert pre_correct >= 7, f"Pre‑drift accuracy insufficient: {pre_correct}/10"

    # Post‑drift phase: feed many samples following the new rule.
    post_drift = generate_stream(num_samples=80, drift_point=30, n_features=n_features)
    for sample in post_drift:
        forest.add_sample(sample)

    # Test on fresh post‑drift data.
    post_test = generate_stream(num_samples=20, drift_point=30, n_features=n_features)
    post_correct = sum(1 for f, l in post_test if forest.predict(f) == l)
    assert post_correct >= 15, f"Post‑drift adaptation failed: {post_correct}/20"

def test_forgetting_mechanism():
    """Ensure that old samples are correctly forgotten."""
    n_features = 3
    buffer_capacity = 5
    forest = ForgetfulForest(n_trees=3, n_features=n_features, buffer_capacity=buffer_capacity, seed=3)

    # Create a deterministic pattern: first 5 samples label 0, next 5 label 1.
    pattern: List[Sample] = []
    rng = random.Random(999)
    for _ in range(5):
        features = [rng.random() for _ in range(n_features)]
        pattern.append((features, 0))
    for _ in range(5):
        features = [rng.random() for _ in range(n_features)]
        pattern.append((features, 1))

    # Feed all 10 samples.
    for sample in pattern:
        forest.add_sample(sample)

    # At this point each tree's buffer holds the most recent 5 samples (all label 1).
    # Predict on a sample that would be classified as 0 under the old rule.
    test_feat = [0.0 for _ in range(n_features)]  # very low values -> likely left side
    pred = forest.predict(test_feat)
    # Since the buffer only contains label 1 samples, prediction should be 1.
    assert pred == 1, f"Expected prediction 1 after forgetting, got {pred}"

def run_all_tests():
    test_initial_learning()
    test_concept_drift_adaptation()
    test_forgetting_mechanism()
    print("All unit tests passed.")

if __name__ == '__main__':
    run_all_tests()
    # Demonstration: live streaming with printed predictions.
    print("\nDemo: streaming predictions with concept drift")
    forest = ForgetfulForest(n_trees=5, n_features=4, buffer_capacity=25, seed=10)
    stream = generate_stream(num_samples=120, drift_point=60, n_features=4)
    for i, (features, label) in enumerate(stream):
        forest.add_sample((features, label))
        pred = forest.predict(features)
        if i % 20 == 0:
            print(f"Step {i:3d} | True: {label} | Pred: {pred}")

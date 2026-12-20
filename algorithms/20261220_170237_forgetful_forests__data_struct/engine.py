from __future__ import annotations

import random
from collections import Counter, deque
from typing import List, Tuple, Deque, Dict

from .types import Sample, ClassCounts


class DecisionStump:
    """
    A very lightweight decision tree of depth 1 (stump) that can be updated
    incrementally and forget old observations.

    The stump splits on a single feature at a fixed threshold.
    For each side of the split we keep a Counter of class occurrences.
    """

    def __init__(self, n_features: int, buffer_capacity: int, rng: random.Random):
        """
        Parameters
        ----------
        n_features: int
            Dimensionality of the feature space.
        buffer_capacity: int
            Maximum number of samples stored for forgetting.
        rng: random.Random
            Random generator for reproducible feature/threshold selection.
        """
        if n_features <= 0:
            raise ValueError("Number of features must be positive")
        if buffer_capacity <= 0:
            raise ValueError("Buffer capacity must be positive")

        self.n_features: int = n_features
        self.buffer_capacity: int = buffer_capacity
        self.rng: random.Random = rng

        # Randomly pick a feature to split on.
        self.feature_index: int = self.rng.randrange(self.n_features)

        # Threshold will be adjusted lazily; start with 0.0.
        self.threshold: float = 0.0

        # Class counts for left (<=) and right (>) partitions.
        self.left_counts: ClassCounts = Counter()
        self.right_counts: ClassCounts = Counter()

        # FIFO buffer of recent samples for forgetting.
        self.buffer: Deque[Sample] = deque(maxlen=self.buffer_capacity)

        # Track min/max observed values for the chosen feature to set a reasonable threshold.
        self._min_val: float = float('inf')
        self._max_val: float = float('-inf')

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    def _update_threshold(self, value: float) -> None:
        """Adjust stored min/max and recompute threshold as midpoint."""
        if value < self._min_val:
            self._min_val = value
        if value > self._max_val:
            self._max_val = value
        # Avoid degenerate case where min == max.
        if self._max_val > self._min_val:
            self.threshold = (self._min_val + self._max_val) / 2.0
        else:
            self.threshold = self._min_val  # all values equal

    def _add_counts(self, sample: Sample) -> None:
        """Increment class counters according to the sample's side."""
        features, label = sample
        value = features[self.feature_index]
        if value <= self.threshold:
            self.left_counts[label] += 1
        else:
            self.right_counts[label] += 1

    def _remove_counts(self, sample: Sample) -> None:
        """Decrement class counters when a sample expires from the buffer."""
        features, label = sample
        value = features[self.feature_index]
        if value <= self.threshold:
            if self.left_counts[label] > 0:
                self.left_counts[label] -= 1
        else:
            if self.right_counts[label] > 0:
                self.right_counts[label] -= 1

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def update(self, sample: Sample) -> None:
        """
        Incorporate a new sample into the stump, possibly evicting the oldest
        sample to respect the buffer capacity.
        """
        features, _ = sample
        value = features[self.feature_index]

        # Update threshold before counting so the new sample is placed correctly.
        self._update_threshold(value)

        # Add new sample to buffer and counts.
        self.buffer.append(sample)
        self._add_counts(sample)

        # If the buffer overflowed, deque automatically discards the oldest sample.
        # We must adjust counts for the discarded sample.
        if len(self.buffer) > self.buffer_capacity:
            # This branch is unreachable because deque(maxlen) discards automatically,
            # but we keep the logic for clarity.
            evicted = self.buffer.popleft()
            self._remove_counts(evicted)

    def predict(self, features: List[float]) -> int:
        """
        Predict the class label for a given feature vector.
        Returns the majority class on the side of the split; defaults to 0
        if no information is available.
        """
        if not self.left_counts and not self.right_counts:
            return 0  # no data seen yet

        value = features[self.feature_index]
        if value <= self.threshold:
            if not self.left_counts:
                return 0
            return self.left_counts.most_common(1)[0][0]
        else:
            if not self.right_counts:
                return 0
            return self.right_counts.most_common(1)[0][0]


class ForgetfulForest:
    """
    Ensemble of decision stumps that forget old observations.
    Each stump maintains its own FIFO buffer; the forest aggregates predictions
    via majority voting.
    """

    def __init__(self, n_trees: int, n_features: int, buffer_capacity: int, seed: int = 42):
        """
        Parameters
        ----------
        n_trees: int
            Number of stumps in the ensemble.
        n_features: int
            Dimensionality of the input feature vectors.
        buffer_capacity: int
            Maximum number of samples each stump retains.
        seed: int
            Random seed for reproducibility.
        """
        if n_trees <= 0:
            raise ValueError("Number of trees must be positive")
        self.rng = random.Random(seed)
        self.trees: List[DecisionStump] = [
            DecisionStump(n_features, buffer_capacity, self.rng) for _ in range(n_trees)
        ]

    def add_sample(self, sample: Sample) -> None:
        """Feed a new sample to every tree in the forest."""
        for tree in self.trees:
            tree.update(sample)

    def predict(self, features: List[float]) -> int:
        """
        Predict the class label by majority vote across all trees.
        Ties are broken by returning the smallest label.
        """
        votes: Counter[int] = Counter()
        for tree in self.trees:
            pred = tree.predict(features)
            votes[pred] += 1
        if not votes:
            return 0
        # Resolve ties deterministically.
        max_votes = max(votes.values())
        candidates = [label for label, cnt in votes.items() if cnt == max_votes]
        return min(candidates)

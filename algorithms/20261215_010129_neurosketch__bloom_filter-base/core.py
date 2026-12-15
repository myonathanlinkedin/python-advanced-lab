import math
from typing import List, Any, Iterable


def _make_hash_seeds(k: int) -> List[int]:
    """Generate k deterministic 64‑bit seeds."""
    # Fixed seed ensures reproducibility across runs.
    rng = random.Random(0)
    return [rng.getrandbits(64) for _ in range(k)]


def _hash(item: Any, seed: int, m: int) -> int:
    """Hash an item with a given seed into range [0, m)."""
    # Combine Python's built‑in hash with the seed.
    return (hash(item) ^ seed) % m


class BloomFilter:
    """Simple Bloom filter with deterministic hash functions."""

    def __init__(self, m: int, k: int):
        """
        Parameters
        ----------
        m : int
            Number of bits in the filter.
        k : int
            Number of hash functions.
        """
        if m <= 0 or k <= 0:
            raise ValueError("m and k must be positive integers")
        self.m = m
        self.k = k
        self.bits = bytearray(m)          # 0/1 stored as bytes
        self._seeds = _make_hash_seeds(k)

    def _indices(self, item: Any) -> List[int]:
        """Return the list of bit positions for *item*."""
        return [_hash(item, seed, self.m) for seed in self._seeds]

    def add(self, item: Any) -> None:
        for idx in self._indices(item):
            self.bits[idx] = 1

    def query(self, item: Any) -> bool:
        """Return True if *item* is possibly in the set."""
        return all(self.bits[idx] for idx in self._indices(item))

    def get_bit_vector(self, item: Any) -> List[int]:
        """Return the binary vector (list of 0/1) for *item*."""
        return [self.bits[idx] for idx in self._indices(item)]


class NeuroSketch:
    """
    A Bloom‑filter based sketch that learns a linear model (weights per bit)
    to estimate a numeric measurement associated with items.
    """

    def __init__(self, m: int = 1024, k: int = 4, lr: float = 0.01):
        """
        Parameters
        ----------
        m : int
            Size of the underlying Bloom filter (number of bits).
        k : int
            Number of hash functions.
        lr : float
            Learning rate for online stochastic gradient descent.
        """
        if not (0 < lr <= 1):
            raise ValueError("learning rate must be in (0, 1]")
        self.bloom = BloomFilter(m, k)
        self.lr = lr
        self.k = k
        self.weights = [0.0] * m          # Linear model weights, one per bit

    def _bit_indices(self, item: Any) -> List[int]:
        """Convenient wrapper returning the indices of set bits for *item*."""
        return self.bloom._indices(item)

    def _predict(self, indices: List[int]) -> float:
        """Linear prediction = sum of weights at the given indices."""
        return sum(self.weights[i] for i in indices)

    def add(self, item: Any, value: float) -> None:
        """
        Incorporate a new observation (item, value) into the sketch.
        Performs an online SGD update of the linear model.
        """
        indices = self._bit_indices(item)
        # Bloom filter update (bits become 1)
        for i in indices:
            self.bloom.bits[i] = 1

        # Linear model update
        pred = self._predict(indices)
        error = value - pred
        # Distribute the error equally among the k active bits.
        delta = self.lr * error / self.k
        for i in indices:
            self.weights[i] += delta

    def estimate(self, item: Any) -> float:
        """
        Return the current estimated value for *item*.
        If the Bloom filter reports a definite miss, returns 0.0.
        """
        if not self.bloom.query(item):
            return 0.0
        indices = self._bit_indices(item)
        return self._predict(indices)

    def batch_add(self, items: Iterable[Any], values: Iterable[float]) -> None:
        """Convenient batch insertion."""
        for it, val in zip(items, values):
            self.add(it, val)

    def __len__(self) -> int:
        """Number of distinct items ever added (upper‑bounded by Bloom capacity)."""
        # Approximate by counting set bits; not exact but useful.
        return sum(self.bloom.bits)

    def __repr__(self) -> str:
        return (f"NeuroSketch(m={self.bloom.m}, k={self.k}, lr={self.lr}, "
                f"weights_mean={sum(self.weights)/len(self.weights):.4f})")

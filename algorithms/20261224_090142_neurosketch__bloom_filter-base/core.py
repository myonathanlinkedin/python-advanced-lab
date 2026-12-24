import math
import random
from typing import List, Any, Callable


def _hash(item: Any, seed: int, size: int) -> int:
    """Simple mixed hash using built‑in hash and a seed."""
    return (hash(item) ^ seed) % size


class CountingBloomFilter:
    """Counting Bloom filter with k hash functions."""

    def __init__(self, size: int, hash_count: int):
        if size <= 0 or hash_count <= 0:
            raise ValueError("size and hash_count must be positive")
        self.size = size
        self.hash_count = hash_count
        self.counters: List[int] = [0] * size
        # Pre‑generate seeds for reproducible hash functions
        random.seed(0)
        self.seeds: List[int] = [random.randrange(1 << 30) for _ in range(hash_count)]

    def _positions(self, item: Any) -> List[int]:
        return [_hash(item, seed, self.size) for seed in self.seeds]

    def add(self, item: Any, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be non‑negative")
        for pos in self._positions(item):
            self.counters[pos] += count

    def estimate(self, item: Any) -> int:
        """Standard counting Bloom estimate: minimum counter among positions."""
        return min(self.counters[pos] for pos in self._positions(item))


class SimpleNeuralNetwork:
    """Single‑hidden‑layer feed‑forward network with sigmoid activation."""

    def __init__(self, input_size: int = 1, hidden_size: int = 4,
                 output_size: int = 1, learning_rate: float = 0.01):
        self.lr = learning_rate
        # Initialize weights with small random values
        random.seed(1)
        self.w1: List[List[float]] = [[random.uniform(-0.1, 0.1) for _ in range(input_size)]
                                      for _ in range(hidden_size)]
        self.b1: List[float] = [0.0 for _ in range(hidden_size)]
        self.w2: List[List[float]] = [[random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
                                      for _ in range(output_size)]
        self.b2: List[float] = [0.0 for _ in range(output_size)]

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _sigmoid_derivative(y: float) -> float:
        # y = sigmoid(x)
        return y * (1.0 - y)

    def _forward(self, x: List[float]) -> List[float]:
        # Hidden layer
        self.z1 = [sum(w_i * x_i for w_i, x_i in zip(row, x)) + b
                   for row, b in zip(self.w1, self.b1)]
        self.a1 = [self._sigmoid(z) for z in self.z1]
        # Output layer (linear activation)
        self.z2 = [sum(w_i * a_i for w_i, a_i in zip(row, self.a1)) + b
                   for row, b in zip(self.w2, self.b2)]
        return self.z2

    def predict(self, x_val: float) -> float:
        out = self._forward([x_val])[0]
        return out

    def train_step(self, x_val: float, target: float) -> None:
        # Forward pass
        out = self._forward([x_val])[0]
        # Compute output error (MSE derivative)
        error = out - target
        # Backpropagation for output layer (linear)
        delta2 = [error]  # shape (output_size,)
        # Gradients for w2 and b2
        dw2 = [[delta2[0] * a1_i for a1_i in self.a1]]
        db2 = [delta2[0]]
        # Backprop to hidden layer
        delta1 = [self._sigmoid_derivative(a1_i) *
                  sum(delta2[0] * w2_ij for w2_ij in self.w2[0])
                  for a1_i in self.a1]
        # Gradients for w1 and b1
        dw1 = [[delta1_j * x_val for _ in range(len(self.w1[0]))] for delta1_j in delta1]
        db1 = delta1
        # Update weights and biases
        for i in range(len(self.w2)):
            for j in range(len(self.w2[0])):
                self.w2[i][j] -= self.lr * dw2[i][j]
            self.b2[i] -= self.lr * db2[i]
        for i in range(len(self.w1)):
            for j in range(len(self.w1[0])):
                self.w1[i][j] -= self.lr * dw1[i][j]
            self.b1[i] -= self.lr * db1[i]


class NeuroSketch:
    """
    Bloom‑filter based sketch with an attached neural network that learns
    to correct the raw counting Bloom estimate.
    """

    def __init__(self,
                 bf_size: int = 1024,
                 bf_hashes: int = 4,
                 hidden_size: int = 8,
                 learning_rate: float = 0.01):
        self.bloom = CountingBloomFilter(bf_size, bf_hashes)
        self.nn = SimpleNeuralNetwork(input_size=1,
                                      hidden_size=hidden_size,
                                      output_size=1,
                                      learning_rate=learning_rate)

    def add(self, item: Any, true_count: int = 1) -> None:
        """
        Insert an item with its true count.
        The neural network is trained online to map the raw Bloom estimate
        to the true count.
        """
        if true_count < 0:
            raise ValueError("true_count must be non‑negative")
        # Update Bloom filter first
        self.bloom.add(item, true_count)
        # Obtain raw estimate after insertion (may be over‑estimate)
        raw = float(self.bloom.estimate(item))
        # Train NN to predict true_count from raw
        self.nn.train_step(raw, float(true_count))

    def estimate(self, item: Any) -> float:
        """
        Return the neural‑network‑corrected estimate for *item*.
        If the item has never been seen, the Bloom estimate is zero,
        and the NN will output a value close to zero.
        """
        raw = float(self.bloom.estimate(item))
        corrected = self.nn.predict(raw)
        # Clamp to non‑negative values
        return max(0.0, corrected)

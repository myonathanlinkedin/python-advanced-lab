"""
main.py
---------

Unit‑test suite and a tiny demonstration for the linear regression utilities
implemented in core.py.  The tests are exhaustive with respect to typical edge
cases and verify numerical convergence on synthetic data.
"""

import math
import random
import unittest
from typing import List

from core import (
    LinearRegressionModel,
    train_linear_regression,
    predict,
    mean_squared_error,
)


def _synthetic_linear_data(
    n_samples: int,
    n_features: int,
    true_weights: List[float],
    true_bias: float,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> tuple[list[list[float]], list[float]]:
    """
    Generate a synthetic dataset following y = bias + Σ w_i * x_i + ε,
    where ε ~ N(0, noise_std²).
    """
    rng = random.Random(seed)
    X = [[rng.uniform(-10, 10) for _ in range(n_features)] for _ in range(n_samples)]
    y = [
        true_bias + sum(w * xi for w, xi in zip(true_weights, x_row))
        + rng.gauss(0, noise_std)
        for x_row in X
    ]
    return X, y


class TestLinearRegression(unittest.TestCase):
    def test_training_converges_to_known_parameters(self):
        """Model should recover parameters of a noise‑free linear system."""
        true_w = [2.5, -1.3, 0.7]
        true_b = 4.2
        X, y = _synthetic_linear_data(
            n_samples=200,
            n_features=3,
            true_weights=true_w,
            true_bias=true_b,
            noise_std=0.0,
            seed=42,
        )
        model = train_linear_regression(
            X,
            y,
            learning_rate=0.05,
            epochs=5000,
            tolerance=1e-9,
            seed=0,
        )
        # Verify each learned weight is within a small tolerance
        for learned, expected in zip(model.weights, true_w):
            self.assertAlmostEqual(learned, expected, places=4)
        self.assertAlmostEqual(model.bias, true_b, places=4)

    def test_predict_output_length(self):
        """Prediction list length must equal number of input rows."""
        X, y = _synthetic_linear_data(
            n_samples=10,
            n_features=2,
            true_weights=[1.0, -2.0],
            true_bias=0.5,
            seed=1,
        )
        model = train_linear_regression(X, y, learning_rate=0.1, epochs=1000, seed=1)
        preds = predict(model, X)
        self.assertEqual(len(preds), len(X))

    def test_mean_squared_error_computation(self):
        """MSE should match manual calculation on a tiny example."""
        y_true = [3.0, -0.5, 2.0, 7.0]
        y_pred = [2.5, 0.0, 2.0, 8.0]
        expected = ((0.5) ** 2 + (-0.5) ** 2 + 0.0 ** 2 + (-1.0) ** 2) / 4
        self.assertAlmostEqual(mean_squared_error(y_true, y_pred), expected)

    def test_error_on_dimension_mismatch(self):
        """Mismatched dimensions should raise ValueError."""
        X = [[1, 2], [3, 4]]
        y = [1]  # Wrong length
        with self.assertRaises(ValueError):
            train_linear_regression(X, y)

        model = LinearRegressionModel(weights=[0.1, 0.2], bias=0.0)
        with self.assertRaises(ValueError):
            predict(model, [[1, 2, 3]])  # Too many features

    def test_error_on_empty_input(self):
        """Empty inputs must raise ValueError."""
        with self.assertRaises(ValueError):
            train_linear_regression([], [])
        model = LinearRegressionModel(weights=[], bias=0.0)
        with self.assertRaises(ValueError):
            predict(model, [])

    def test_training_with_noise_still_approximates(self):
        """Even with Gaussian noise the learned parameters should be close."""
        true_w = [1.5, -0.8]
        true_b = -2.0
        X, y = _synthetic_linear_data(
            n_samples=500,
            n_features=2,
            true_weights=true_w,
            true_bias=true_b,
            noise_std=0.5,
            seed=123,
        )
        model = train_linear_regression(
            X,
            y,
            learning_rate=0.02,
            epochs=8000,
            tolerance=1e-8,
            seed=7,
        )
        for learned, expected in zip(model.weights, true_w):
            self.assertAlmostEqual(learned, expected, places=1)
        self.assertAlmostEqual(model.bias, true_b, places=1)


def demo() -> None:
    """Simple demonstration printing learned parameters and MSE."""
    true_w = [3.0, -2.0, 0.5]
    true_b = 1.0
    X, y = _synthetic_linear_data(
        n_samples=100,
        n_features=3,
        true_weights=true_w,
        true_bias=true_b,
        noise_std=0.3,
        seed=2023,
    )
    model = train_linear_regression(
        X,
        y,
        learning_rate=0.03,
        epochs=5000,
        tolerance=1e-9,
        seed=42,
    )
    preds = predict(model, X)
    mse = mean_squared_error(y, preds)
    print("Learned weights :", ["{:.4f}".format(w) for w in model.weights])
    print("Learned bias   :", f"{model.bias:.4f}")
    print("Training MSE   :", f"{mse:.6f}")


if __name__ == "__main__":
    # Run unit tests
    unittest.main(exit=False)

    # Run a quick demo
    print("\n--- Demo of Linear Regression on Synthetic Compiler Feature Data ---")
    demo()

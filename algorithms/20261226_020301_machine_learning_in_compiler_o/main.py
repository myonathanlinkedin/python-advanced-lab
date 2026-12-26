"""
main.py
---------

Unit‑test suite for the LinearRegression implementation in core.py.
All tests are deterministic and run without external dependencies.
"""

import unittest
from typing import List, Tuple

from core import LinearRegression, extract_features


class TestLinearRegression(unittest.TestCase):
    def test_simple_univariate(self) -> None:
        # y = 2*x + 3
        X = [[float(i)] for i in range(10)]
        y = [2.0 * i + 3.0 for i in range(10)]

        model = LinearRegression(learning_rate=0.05, epochs=2000, seed=0)
        model.fit(X, y)

        preds = model.predict(X)
        for p, t in zip(preds, y):
            self.assertAlmostEqual(p, t, places=4)

        r2 = model.score(X, y)
        self.assertGreaterEqual(r2, 0.9999)

    def test_multivariate(self) -> None:
        # y = 5*x1 + 2*x2 + 1
        X = [[float(i), float(i * i)] for i in range(10)]
        y = [5.0 * i + 2.0 * (i * i) + 1.0 for i in range(10)]

        model = LinearRegression(learning_rate=0.001, epochs=5000, seed=1)
        model.fit(X, y)

        preds = model.predict(X)
        for p, t in zip(preds, y):
            self.assertAlmostEqual(p, t, places=3)

        self.assertGreaterEqual(model.score(X, y), 0.99)

    def test_feature_extractor(self) -> None:
        metrics: Tuple[int, int, int] = (30, 10, 60)
        features = extract_features(metrics)
        self.assertEqual(len(features), 3)
        self.assertAlmostEqual(sum(features), 1.0)

    def test_error_on_unfitted_predict(self) -> None:
        model = LinearRegression()
        with self.assertRaises(ValueError):
            model.predict([[1.0, 2.0]])

    def test_error_on_dimension_mismatch(self) -> None:
        X_train = [[1.0, 2.0], [3.0, 4.0]]
        y_train = [5.0, 6.0]
        model = LinearRegression()
        model.fit(X_train, y_train)

        X_bad = [[1.0, 2.0, 3.0]]  # three features instead of two
        with self.assertRaises(ValueError):
            model.predict(X_bad)

    def test_error_on_empty_data(self) -> None:
        model = LinearRegression()
        with self.assertRaises(ValueError):
            model.fit([], [])

    def test_error_on_mismatched_lengths(self) -> None:
        model = LinearRegression()
        with self.assertRaises(ValueError):
            model.fit([[1.0], [2.0]], [1.0])  # X has 2 samples, y has 1

    def test_deterministic_training(self) -> None:
        X = [[float(i)] for i in range(5)]
        y = [3.0 * i + 2.0 for i in range(5)]

        model_a = LinearRegression(learning_rate=0.1, epochs=500, seed=123)
        model_b = LinearRegression(learning_rate=0.1, epochs=500, seed=123)

        model_a.fit(X, y)
        model_b.fit(X, y)

        self.assertEqual(model_a.weights, model_b.weights)


if __name__ == '__main__':
    unittest.main(verbosity=2)

# End of main.py

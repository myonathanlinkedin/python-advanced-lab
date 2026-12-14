"""
main.py
---------

Unit‑test suite and demonstration entry‑point for the ML‑in‑Compiler
reference implementation defined in ``core.py``.
"""

import math
import random
import unittest
from typing import List, Tuple

# Import the core module symbols
from core import LinearRegressionSGD, CompilerOptimizationPredictor


class TestLinearRegressionSGD(unittest.TestCase):
    def setUp(self) -> None:
        # Deterministic synthetic data: y = 2 + 3*x1 - 1.5*x2
        self.X = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, -1.0],
        ]
        self.y = [2.0, 5.0, 0.5, 3.5, 6.5]

    def test_fit_and_predict(self) -> None:
        model = LinearRegressionSGD(learning_rate=0.05, epochs=2000, seed=123)
        model.fit(self.X, self.y)
        # Verify learned weights are close to the ground truth
        w0, w1, w2 = model.weights
        self.assertAlmostEqual(w0, 2.0, places=2)
        self.assertAlmostEqual(w1, 3.0, places=2)
        self.assertAlmostEqual(w2, -1.5, places=2)

        # Predict on a new point
        pred = model.predict([[4.0, 2.0]])[0]
        expected = 2.0 + 3.0 * 4.0 - 1.5 * 2.0
        self.assertAlmostEqual(pred, expected, places=2)

    def test_invalid_inputs(self) -> None:
        model = LinearRegressionSGD()
        with self.assertRaises(ValueError):
            model.fit([], [])
        with self.assertRaises(ValueError):
            model.fit([[1, 2]], [])
        with self.assertRaises(ValueError):
            model.fit([[1, 2], [3]], [1, 2])
        # Predict before fit
        with self.assertRaises(RuntimeError):
            model.predict([[0, 0]])

    def test_deterministic_training(self) -> None:
        # Two models with identical data and seed must converge to identical weights
        model_a = LinearRegressionSGD(learning_rate=0.03, epochs=1500, seed=777)
        model_b = LinearRegressionSGD(learning_rate=0.03, epochs=1500, seed=777)
        model_a.fit(self.X, self.y)
        model_b.fit(self.X, self.y)
        self.assertEqual(model_a.weights, model_b.weights)


class TestCompilerOptimizationPredictor(unittest.TestCase):
    def setUp(self) -> None:
        # Flags correspond to four hypothetical optimization levels
        self.flags = ["-O0", "-O1", "-O2", "-O3"]
        self.predictor = CompilerOptimizationPredictor(self.flags)

        # Feature space: [code_size (KB), loop_depth, branch_factor]
        random.seed(0)
        self.training_data: List[Tuple[str, List[List[float]], List[float]]] = []

        # Generate synthetic runtimes:
        #   -O0: baseline + 0.5*size
        #   -O1: baseline - 0.2*size + 0.1*loop_depth
        #   -O2: baseline - 0.4*size + 0.05*loop_depth + 0.02*branch_factor
        #   -O3: baseline - 0.6*size + 0.03*loop_depth - 0.01*branch_factor
        baseline = 100.0
        for flag in self.flags:
            X: List[List[float]] = []
            y: List[float] = []
            for _ in range(30):
                size = random.uniform(10, 200)          # KB
                depth = random.randint(1, 10)           # loop nesting
                branch = random.uniform(0.5, 5.0)        # avg branches per block
                X.append([size, depth, branch])
                if flag == "-O0":
                    runtime = baseline + 0.5 * size
                elif flag == "-O1":
                    runtime = baseline - 0.2 * size + 0.1 * depth
                elif flag == "-O2":
                    runtime = baseline - 0.4 * size + 0.05 * depth + 0.02 * branch
                else:  # -O3
                    runtime = baseline - 0.6 * size + 0.03 * depth - 0.01 * branch
                # Add small Gaussian noise
                runtime += random.gauss(0, 0.5)
                y.append(runtime)
            self.training_data.append((flag, X, y))

        # Register data with the predictor
        for flag, X, y in self.training_data:
            self.predictor.add_training_data(flag, X, y, learning_rate=0.001, epochs=3000, seed=99)

        # Train all models
        self.predictor.train_all()

    def test_models_trained(self) -> None:
        for flag in self.flags:
            model = self.predictor._models[flag]
            self.assertTrue(model.weights)  # non‑empty weight tuple

    def test_optimal_selection(self) -> None:
        # Construct a feature vector where -O3 should be best (large size)
        features = [180.0, 4, 2.0]  # large code size
        best = self.predictor.select_optimal_flag(features)
        self.assertEqual(best, "-O3")

        # Small code size where -O0 may be competitive
        features_small = [12.0, 2, 1.0]
        best_small = self.predictor.select_optimal_flag(features_small)
        self.assertEqual(best_small, "-O0")

        # Medium size where -O2 is expected to win
        features_mid = [80.0, 5, 3.0]
        best_mid = self.predictor.select_optimal_flag(features_mid)
        self.assertEqual(best_mid, "-O2")

    def test_error_handling(self) -> None:
        empty_predictor = CompilerOptimizationPredictor()
        with self.assertRaises(RuntimeError):
            empty_predictor.select_optimal_flag([1.0, 2.0, 3.0])

        # Register a flag but do not train it
        empty_predictor.add_training_data("-O0", [[1.0, 2.0, 3.0]], [10.0])
        with self.assertRaises(RuntimeError):
            empty_predictor.select_optimal_flag([1.0, 2.0, 3.0])


def demo() -> None:
    """
    Simple demonstration that prints the selected optimization flag
    for a random program description.
    """
    predictor = CompilerOptimizationPredictor(["-O0", "-O1", "-O2", "-O3"])
    # Tiny synthetic dataset (normally you would collect real measurements)
    X_demo = [[50.0, 3, 1.5], [120.0, 6, 2.2]]
    y_demo_o2 = [100.0 - 0.4 * 50.0 + 0.05 * 3 + 0.02 * 1.5,
                 100.0 - 0.4 * 120.0 + 0.05 * 6 + 0.02 * 2.2]
    predictor.add_training_data("-O2", X_demo, y_demo_o2, learning_rate=0.005, epochs=2000, seed=7)
    predictor.train_all()

    # Random program features
    prog_features = [90.0, 4, 2.0]
    chosen = predictor.select_optimal_flag(prog_features)
    print(f"Chosen optimization flag for features {prog_features}: {chosen}")


if __name__ == "__main__":
    # Run unit tests
    unittest.main(exit=False)

    # Run the demo
    demo()

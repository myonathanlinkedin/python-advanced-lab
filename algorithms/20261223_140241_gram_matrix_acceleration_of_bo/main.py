"""
main.py
Unit‑test suite and demonstration for the Gram‑matrix‑accelerated boosting
regressor defined in core.py.  All tests are deterministic and rely only on
the Python standard library.
"""

import random
import math
from typing import List
from core import BoostedLinearRegressor, compute_gram, matmul, transpose, gaussian_elimination


def _almost_equal(a: float, b: float, eps: float = 1e-6) -> bool:
    return abs(a - b) <= eps


def test_gram_matrix():
    X = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]
    G = compute_gram(X)
    # Expected G = Xᵀ·X
    XT = transpose(X)
    expected = matmul(XT, X)
    assert G == expected, "Gram matrix computation failed"


def test_gaussian_elimination():
    A = [
        [2.0, 1.0, -1.0],
        [-3.0, -1.0, 2.0],
        [-2.0, 1.0, 2.0],
    ]
    b = [8.0, -11.0, -3.0]
    x = gaussian_elimination(A, b)
    # Known solution: [2, 3, -1]
    expected = [2.0, 3.0, -1.0]
    for xi, ei in zip(x, expected):
        assert _almost_equal(xi, ei), f"Gaussian elimination error: {x} vs {expected}"


def _generate_synthetic_data(
    n_samples: int, n_features: int, noise_std: float = 0.0, seed: int = 42
) -> tuple[List[List[float]], List[float], List[float]]:
    """
    Generate a linear model y = X·β + ε with optional Gaussian noise.
    Returns (X, y, true_beta).
    """
    rng = random.Random(seed)
    true_beta = [rng.uniform(-5, 5) for _ in range(n_features)]
    X = [[rng.uniform(-10, 10) for _ in range(n_features)] for _ in range(n_samples)]
    y = []
    for row in X:
        val = sum(c * x for c, x in zip(true_beta, row))
        if noise_std > 0.0:
            val += rng.gauss(0.0, noise_std)
        y.append(val)
    return X, y, true_beta


def test_regressor_convergence():
    X, y, true_beta = _generate_synthetic_data(n_samples=50, n_features=3, noise_std=0.0)
    model = BoostedLinearRegressor(n_estimators=200, learning_rate=0.2)
    model.fit(X, y)

    # Coefficients should be close to true_beta
    for est, true in zip(model.coef_, true_beta):
        assert _almost_equal(est, true, eps=1e-4), f"Coefficient mismatch: {est} vs {true}"

    # Intercept should be near zero (no bias term in data generation)
    assert _almost_equal(model.intercept_, 0.0, eps=1e-4)


def test_regressor_with_noise():
    X, y, true_beta = _generate_synthetic_data(
        n_samples=80, n_features=4, noise_std=0.5, seed=7
    )
    model = BoostedLinearRegressor(n_estimators=300, learning_rate=0.15)
    model.fit(X, y)
    r2 = model.score(X, y)
    # With modest noise we expect a reasonably high R²
    assert r2 > 0.85, f"R² too low: {r2}"


def test_predict_shape():
    X, y, _ = _generate_synthetic_data(10, 2)
    model = BoostedLinearRegressor(n_estimators=50, learning_rate=0.1)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y), "Prediction length mismatch"


def run_all_tests():
    test_gram_matrix()
    test_gaussian_elimination()
    test_regressor_convergence()
    test_regressor_with_noise()
    test_predict_shape()
    print("All unit tests passed.")


if __name__ == "__main__":
    run_all_tests()
    # Demonstration with a tiny dataset
    X_demo = [[1.0, 2.0], [2.0, 0.5], [3.0, 4.0]]
    y_demo = [5.0, 4.0, 10.0]
    demo_model = BoostedLinearRegressor(n_estimators=150, learning_rate=0.1)
    demo_model.fit(X_demo, y_demo)
    print("Fitted coefficients:", demo_model.coef_)
    print("Intercept:", demo_model.intercept_)
    print("Predictions:", demo_model.predict(X_demo))

# End of main.py

"""
core.py
---------

Pure‑Python implementation of a tiny linear regression model using batch gradient
descent.  The module is deliberately self‑contained, type‑annotated and free of
external dependencies, making it suitable for deterministic unit testing and
educational purposes in the context of “Machine Learning in Compiler Optimization”.

The model can be employed to predict a numeric optimisation score from a vector of
compiler‑extracted features.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(slots=True)
class LinearRegressionModel:
    """
    Simple linear regression model: y ≈ bias + Σ_i weight_i * x_i
    """
    weights: List[float]
    bias: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.weights, list):
            raise TypeError("weights must be a list of floats")
        if not all(isinstance(w, (int, float)) for w in self.weights):
            raise TypeError("all weights must be numeric")
        if not isinstance(self.bias, (int, float)):
            raise TypeError("bias must be numeric")


def _validate_matrix_vector(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
) -> Tuple[int, int]:
    """
    Validate dimensions of X (n_samples × n_features) and y (n_samples).
    Returns (n_samples, n_features).
    Raises ValueError on mismatch.
    """
    if not X:
        raise ValueError("Feature matrix X must not be empty")
    n_samples = len(X)
    n_features = len(X[0])
    if any(len(row) != n_features for row in X):
        raise ValueError("All rows in X must have the same number of features")
    if len(y) != n_samples:
        raise ValueError("Length of y must match number of rows in X")
    return n_samples, n_features


def train_linear_regression(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    learning_rate: float = 0.01,
    epochs: int = 1000,
    tolerance: float = 1e-7,
    seed: int | None = None,
) -> LinearRegressionModel:
    """
    Train a LinearRegressionModel using batch gradient descent.

    Parameters
    ----------
    X : sequence of feature vectors (n_samples × n_features)
    y : target values (length n_samples)
    learning_rate : step size for gradient updates
    epochs : maximum number of passes over the data
    tolerance : early‑stop threshold on weight change magnitude
    seed : optional random seed for weight initialization

    Returns
    -------
    LinearRegressionModel with learned parameters.
    """
    n_samples, n_features = _validate_matrix_vector(X, y)

    rng = random.Random(seed)
    # Initialise weights with small random numbers to break symmetry
    weights = [rng.uniform(-0.5, 0.5) for _ in range(n_features)]
    bias = rng.uniform(-0.5, 0.5)

    for epoch in range(epochs):
        # Compute predictions for the whole batch
        preds = [
            bias + sum(w * xi for w, xi in zip(weights, x_row))
            for x_row in X
        ]

        # Compute gradients
        error = [pred - target for pred, target in zip(preds, y)]
        grad_w = [0.0] * n_features
        grad_b = 0.0

        for i in range(n_samples):
            grad_b += error[i]
            for j in range(n_features):
                grad_w[j] += error[i] * X[i][j]

        # Average gradients
        grad_b /= n_samples
        grad_w = [gw / n_samples for gw in grad_w]

        # Parameter update
        max_change = 0.0
        for j in range(n_features):
            delta = -learning_rate * grad_w[j]
            weights[j] += delta
            max_change = max(max_change, abs(delta))
        delta_b = -learning_rate * grad_b
        bias += delta_b
        max_change = max(max_change, abs(delta_b))

        if max_change < tolerance:
            # Converged early
            break

    return LinearRegressionModel(weights=weights, bias=bias)


def predict(model: LinearRegressionModel, X: Sequence[Sequence[float]]) -> List[float]:
    """
    Compute predictions for a batch of feature vectors using a trained model.

    Parameters
    ----------
    model : LinearRegressionModel
    X : sequence of feature vectors (n_samples × n_features)

    Returns
    -------
    List of predicted values (length n_samples).
    """
    if not X:
        raise ValueError("Input X must not be empty")
    n_features = len(model.weights)
    if any(len(row) != n_features for row in X):
        raise ValueError("Each input row must match model dimensionality")
    return [
        model.bias + sum(w * xi for w, xi in zip(model.weights, x_row))
        for x_row in X
    ]


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """
    Compute the mean squared error between true and predicted values.

    Parameters
    ----------
    y_true : true target values
    y_pred : predicted values

    Returns
    -------
    Float MSE.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("Input sequences must not be empty")
    n = len(y_true)
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n

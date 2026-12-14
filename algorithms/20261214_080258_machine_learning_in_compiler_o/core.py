"""
core.py
---------

Pure‑Python implementation of a minimal machine‑learning pipeline
tailored for compiler optimization decisions.

Features
~~~~~~~~
* `LinearRegressionSGD` – deterministic stochastic‑gradient‑descent
  linear regression using only the standard library.
* `CompilerOptimizationPredictor` – maintains a separate regression model
  for each optimization level (e.g., "-O0", "-O1", "-O2", "-O3") and
  selects the level with the lowest predicted runtime.

All public symbols are exported via ``__all__``.
"""

from __future__ import annotations

import random
import math
from typing import List, Tuple, Dict, Iterable, Sequence

__all__: List[str] = [
    "LinearRegressionSGD",
    "CompilerOptimizationPredictor",
]


class LinearRegressionSGD:
    """
    Simple linear regression trained with stochastic gradient descent.

    The model represents ``y ≈ w0 + w1*x1 + … + wn*xn``.
    Training is deterministic: a fixed random seed is used for shuffling.

    Parameters
    ----------
    learning_rate: float
        Step size for gradient updates. Must be > 0.
    epochs: int
        Number of passes over the training data.
    seed: int
        Seed for the internal RNG to guarantee reproducibility.
    """

    def __init__(self, learning_rate: float = 0.01, epochs: int = 500, seed: int = 42) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.lr: float = learning_rate
        self.epochs: int = epochs
        self._seed: int = seed
        self._weights: List[float] = []  # w0 (bias) + w1..wn

    @property
    def weights(self) -> Tuple[float, ...]:
        """Return the learned weights as an immutable tuple."""
        return tuple(self._weights)

    def _predict_one(self, x: Sequence[float]) -> float:
        """Predict a single instance (bias term included)."""
        return sum(w * xi for w, xi in zip(self._weights, (1.0, *x)))

    def predict(self, X: Iterable[Sequence[float]]) -> List[float]:
        """
        Predict target values for a batch of feature vectors.

        Parameters
        ----------
        X: iterable of feature sequences

        Returns
        -------
        List[float] – predicted values
        """
        if not self._weights:
            raise RuntimeError("Model has not been fitted yet")
        return [self._predict_one(x) for x in X]

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        """
        Fit the linear model to the provided data using SGD.

        Parameters
        ----------
        X: sequence of feature vectors (each of equal length)
        y: sequence of target scalars

        Raises
        ------
        ValueError
            If input dimensions are inconsistent or empty.
        """
        if not X or not y:
            raise ValueError("Training data must be non‑empty")
        n_samples = len(X)
        if n_samples != len(y):
            raise ValueError("X and y must have the same number of samples")
        n_features = len(X[0])
        for row in X:
            if len(row) != n_features:
                raise ValueError("All feature vectors must have the same length")

        # Initialise weights (bias + n_features) to zero
        self._weights = [0.0] * (n_features + 1)

        rng = random.Random(self._seed)

        for epoch in range(self.epochs):
            # Deterministic shuffling
            indices = list(range(n_samples))
            rng.shuffle(indices)

            for idx in indices:
                xi = X[idx]
                yi = y[idx]
                y_pred = self._predict_one(xi)
                error = y_pred - yi
                # Update bias
                self._weights[0] -= self.lr * error
                # Update feature weights
                for j, xij in enumerate(xi, start=1):
                    self._weights[j] -= self.lr * error * xij

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(weights={self.weights})"


class CompilerOptimizationPredictor:
    """
    Holds a regression model per optimization flag and predicts the flag
    that yields the smallest runtime for a given feature vector.

    Typical workflow:
        1. ``add_training_data(flag, X, y)`` for each flag.
        2. ``train_all()`` to fit all models.
        3. ``select_optimal_flag(features)`` to obtain the best flag.
    """

    def __init__(self, flags: Sequence[str] | None = None) -> None:
        """
        Parameters
        ----------
        flags: optional iterable of optimization flags (e.g., "-O0").
               If omitted, the predictor starts empty and flags are added
               on first call to ``add_training_data``.
        """
        self._models: Dict[str, LinearRegressionSGD] = {}
        if flags is not None:
            for f in flags:
                self._models[f] = LinearRegressionSGD()

    def add_training_data(
        self,
        flag: str,
        X: Sequence[Sequence[float]],
        y: Sequence[float],
        *,
        learning_rate: float = 0.01,
        epochs: int = 500,
        seed: int = 42,
    ) -> None:
        """
        Register training data for a specific optimization flag.

        If the flag is new, a fresh ``LinearRegressionSGD`` instance is created
        with the supplied hyper‑parameters.
        """
        if flag not in self._models:
            self._models[flag] = LinearRegressionSGD(
                learning_rate=learning_rate, epochs=epochs, seed=seed
            )
        model = self._models[flag]
        # Store data for later training; we accumulate to allow multiple calls.
        if not hasattr(model, "_X_buffer"):
            model._X_buffer = []  # type: ignore[attr-defined]
            model._y_buffer = []  # type: ignore[attr-defined]
        model._X_buffer.extend(X)  # type: ignore[attr-defined]
        model._y_buffer.extend(y)  # type: ignore[attr-defined]

    def train_all(self) -> None:
        """Fit every stored model on its accumulated data."""
        for flag, model in self._models.items():
            X = getattr(model, "_X_buffer", [])
            y = getattr(model, "_y_buffer", [])
            if X and y:
                model.fit(X, y)  # type: ignore[arg-type]
                # Discard buffers to free memory
                del model._X_buffer  # type: ignore[attr-defined]
                del model._y_buffer  # type: ignore[attr-defined]

    def predict_runtime(self, flag: str, features: Sequence[float]) -> float:
        """
        Predict the runtime for a given flag and feature vector.

        Raises
        ------
        KeyError
            If the flag is unknown or its model has not been trained.
        """
        model = self._models[flag]
        if not model.weights:
            raise RuntimeError(f"Model for flag {flag!r} has not been trained")
        return model._predict_one(features)  # type: ignore[attr-defined]

    def select_optimal_flag(self, features: Sequence[float]) -> str:
        """
        Return the flag with the lowest predicted runtime.

        Raises
        ------
        RuntimeError
            If no models have been trained.
        """
        if not self._models:
            raise RuntimeError("No optimization flags have been registered")
        best_flag = None
        best_time = math.inf
        for flag, model in self._models.items():
            if not model.weights:
                raise RuntimeError(f"Model for flag {flag!r} has not been trained")
            pred = model._predict_one(features)  # type: ignore[attr-defined]
            if pred < best_time:
                best_time = pred
                best_flag = flag
        assert best_flag is not None  # for type‑checkers
        return best_flag

    def __repr__(self) -> str:
        flags = ", ".join(sorted(self._models))
        return f"{self.__class__.__name__}(flags=[{flags}])"

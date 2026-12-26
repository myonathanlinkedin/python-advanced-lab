"""
core.py
---------

Pure‑Python implementation of a simple linear regression model trained via
batch gradient descent.  The implementation is deterministic, uses only the
standard library and includes full type hints.

The model is intended as a pedagogical example of how machine‑learning
techniques can be embedded in compiler‑optimization pipelines (e.g. predicting
the best optimization flag from static code features).  No external
dependencies are required.
"""

from __future__ import annotations

import random
import math
from typing import List, Sequence, Tuple


class LinearRegression:
    """
    Linear regression using batch gradient descent.

    Attributes
    ----------
    weights : List[float]
        Model parameters, including the bias term as the first element.
    learning_rate : float
        Step size for gradient updates.
    epochs : int
        Number of passes over the training data.
    """

    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000, seed: int = 42) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: List[float] = []
        random.seed(seed)

    # --------------------------------------------------------------------- #
    # Helper methods (private)
    # --------------------------------------------------------------------- #
    @staticmethod
    def _add_bias(X: Sequence[Sequence[float]]) -> List[List[float]]:
        """Prepend a constant 1.0 to each feature vector for the bias term."""
        return [[1.0, *x] for x in X]

    @staticmethod
    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        """Dot product of two equal‑length vectors."""
        return sum(ai * bi for ai, bi in zip(a, b))

    @staticmethod
    def _vector_add(a: List[float], b: List[float]) -> List[float]:
        """Element‑wise addition of two equal‑length vectors."""
        return [ai + bi for ai, bi in zip(a, b)]

    @staticmethod
    def _scalar_mul(scalar: float, vec: List[float]) -> List[float]:
        """Multiply a vector by a scalar."""
        return [scalar * v for v in vec]

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        """
        Train the model on the provided data.

        Parameters
        ----------
        X : sequence of feature vectors
        y : sequence of target values

        Raises
        ------
        ValueError
            If input dimensions are inconsistent or empty.
        """
        if not X or not y:
            raise ValueError("Training data X and y must be non‑empty")
        if len(X) != len(y):
            raise ValueError("Number of samples in X and y must match")

        Xb = self._add_bias(X)                     # bias‑augmented matrix
        n_features = len(Xb[0])

        # Initialise weights uniformly in [-0.5, 0.5]
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(n_features)]

        for epoch in range(self.epochs):
            # Compute predictions for all samples
            preds = [self._dot(self.weights, xi) for xi in Xb]
            # Compute gradient (mean over samples)
            grad = [0.0] * n_features
            for i in range(len(y)):
                error = preds[i] - y[i]
                for j in range(n_features):
                    grad[j] += error * Xb[i][j]
            grad = [g / len(y) for g in grad]

            # Update weights
            self.weights = self._vector_add(
                self.weights,
                self._scalar_mul(-self.learning_rate, grad)
            )
            # Optional early stopping could be added here

    def predict(self, X: Sequence[Sequence[float]]) -> List[float]:
        """
        Predict target values for given feature vectors.

        Parameters
        ----------
        X : sequence of feature vectors

        Returns
        -------
        List[float]
            Predicted values.

        Raises
        ------
        ValueError
            If the model has not been fitted or input dimensions mismatch.
        """
        if not self.weights:
            raise ValueError("Model has not been fitted yet")
        Xb = self._add_bias(X)
        if len(Xb[0]) != len(self.weights):
            raise ValueError("Feature dimension mismatch between training and prediction data")
        return [self._dot(self.weights, xi) for xi in Xb]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        """
        Compute the coefficient of determination R² of the prediction.

        Parameters
        ----------
        X : sequence of feature vectors
        y : true target values

        Returns
        -------
        float
            R² score (1.0 is perfect prediction).
        """
        y_pred = self.predict(X)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, y_pred))
        mean_y = sum(y) / len(y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)
        return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


# ------------------------------------------------------------------------- #
# Utility: simple synthetic feature extractor for demonstration purposes.
# ------------------------------------------------------------------------- #
def extract_features(code_metrics: Tuple[int, int, int]) -> List[float]:
    """
    Convert a tuple of integer code metrics (e.g., instruction count,
    branch count, loop depth) into a float feature vector.

    This function is deliberately trivial; in a real compiler‑ML pipeline
    it would perform sophisticated static analysis.

    Parameters
    ----------
    code_metrics : Tuple[int, int, int]

    Returns
    -------
    List[float]
        Normalised feature vector.
    """
    total = sum(code_metrics) or 1
    return [m / total for m in code_metrics]


# End of core.py

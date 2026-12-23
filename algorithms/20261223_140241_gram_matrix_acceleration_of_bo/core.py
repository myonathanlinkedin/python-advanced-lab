"""
core.py
Pure‑Python implementation of a Gram‑matrix‑accelerated boosting estimator
for linear temporal response functions.

The module provides:
- Basic linear‑algebra utilities (matrix multiplication, transpose, solving
  linear systems via Gaussian elimination with partial pivoting).
- `BoostedLinearRegressor` class implementing a gradient‑boosting style
  least‑squares fit that re‑uses the pre‑computed Gram matrix at every
  iteration, dramatically reducing per‑iteration cost.

All code relies only on the Python standard library.
"""

from __future__ import annotations
from typing import List, Sequence, Tuple
import math
import copy


Number = float


def transpose(matrix: List[List[Number]]) -> List[List[Number]]:
    """Return the transpose of a rectangular matrix."""
    if not matrix:
        return []
    rows, cols = len(matrix), len(matrix[0])
    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]


def matmul(A: List[List[Number]], B: List[List[Number]]) -> List[List[Number]]:
    """Matrix multiplication A (m×k) · B (k×n) → (m×n)."""
    if not A or not B:
        raise ValueError("Empty matrices are not allowed")
    m, k1 = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if k1 != k2:
        raise ValueError("Incompatible dimensions for multiplication")
    result = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k1):
                s += A[i][p] * B[p][j]
            result[i][j] = s
    return result


def matvec(A: List[List[Number]], v: List[Number]) -> List[Number]:
    """Multiply matrix A (m×n) with vector v (n,) → vector (m,)."""
    if not A:
        raise ValueError("Empty matrix")
    m, n = len(A), len(A[0])
    if len(v) != n:
        raise ValueError("Dimension mismatch in matvec")
    return [sum(A[i][j] * v[j] for j in range(n)) for i in range(m)]


def vec_sub(a: List[Number], b: List[Number]) -> List[Number]:
    """Element‑wise subtraction a - b."""
    if len(a) != len(b):
        raise ValueError("Vector size mismatch")
    return [a[i] - b[i] for i in range(len(a))]


def vec_add(a: List[Number], b: List[Number]) -> List[Number]:
    """Element‑wise addition a + b."""
    if len(a) != len(b):
        raise ValueError("Vector size mismatch")
    return [a[i] + b[i] for i in range(len(a))]


def scalar_mul_vec(alpha: Number, v: List[Number]) -> List[Number]:
    """Multiply vector v by scalar alpha."""
    return [alpha * x for x in v]


def dot(a: List[Number], b: List[Number]) -> Number:
    """Dot product of two vectors."""
    if len(a) != len(b):
        raise ValueError("Vector size mismatch")
    return sum(a[i] * b[i] for i in range(len(a)))


def gaussian_elimination(A: List[List[Number]], b: List[Number]) -> List[Number]:
    """
    Solve linear system A·x = b using Gaussian elimination with partial pivoting.
    Returns solution vector x.
    """
    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("Matrix A must be square")
    if len(b) != n:
        raise ValueError("Right‑hand side dimension mismatch")

    # Build augmented matrix
    M = [A[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        # Partial pivot
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        if math.isclose(M[pivot_row][col], 0.0, abs_tol=1e-12):
            raise ValueError("Matrix is singular or near‑singular")
        # Swap rows
        M[col], M[pivot_row] = M[pivot_row], M[col]

        # Normalize pivot row
        pivot = M[col][col]
        M[col] = [elem / pivot for elem in M[col]]

        # Eliminate below
        for r in range(col + 1, n):
            factor = M[r][col]
            M[r] = [M[r][c] - factor * M[col][c] for c in range(n + 1)]

    # Back substitution
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
    return x


def compute_gram(X: List[List[Number]]) -> List[List[Number]]:
    """
    Compute the Gram matrix G = Xᵀ·X.
    X is a design matrix with shape (samples, features).
    """
    XT = transpose(X)
    return matmul(XT, X)


class BoostedLinearRegressor:
    """
    Gradient‑boosting style linear regressor that leverages the pre‑computed
    Gram matrix to solve the inner linear system at each iteration.

    The update rule at iteration t:
        g_t = -2·Xᵀ·r_t                (gradient of ½‖y‑Xw‖²)
        Δw_t solves G·Δw_t = g_t      (G = Xᵀ·X)
        w_{t+1} = w_t + η·Δw_t
    where η is the learning rate.
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1):
        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.coef_: List[Number] = []   # fitted coefficients (features,)
        self.intercept_: Number = 0.0   # bias term (handled separately)

    def _add_intercept(self, X: List[List[Number]]) -> List[List[Number]]:
        """Append a column of ones to X to model the intercept."""
        return [row + [1.0] for row in X]

    def fit(self, X: List[List[Number]], y: List[Number]) -> BoostedLinearRegressor:
        """
        Fit the model to data.

        Parameters
        ----------
        X : List of List[float]
            Design matrix (samples × features).
        y : List[float]
            Target vector (samples,).

        Returns
        -------
        self
        """
        if not X or not y:
            raise ValueError("Empty training data")
        if len(X) != len(y):
            raise ValueError("Number of samples in X and y must match")

        # Augment X with intercept column
        X_aug = self._add_intercept(X)

        # Pre‑compute Gram matrix G = Xᵀ·X
        G = compute_gram(X_aug)

        # Pre‑compute Xᵀ·y (used for initial gradient)
        XT = transpose(X_aug)
        XTy = matvec(XT, y)

        n_features = len(G)  # includes intercept
        w = [0.0] * n_features  # start from zero vector

        # Residual r = y - X·w (initially y)
        residual = y[:]

        for _ in range(self.n_estimators):
            # Gradient of ½‖r‖² w.r.t w: g = -2·Xᵀ·r
            XTr = matvec(XT, residual)
            grad = scalar_mul_vec(-2.0, XTr)

            # Solve G·Δw = grad
            delta_w = gaussian_elimination(G, grad)

            # Update coefficients
            w = vec_add(w, scalar_mul_vec(self.learning_rate, delta_w))

            # Update residual: r = y - X·w
            pred = matvec(X_aug, w)
            residual = vec_sub(y, pred)

        # Separate intercept from coefficients
        self.intercept_ = w[-1]
        self.coef_ = w[:-1]
        return self

    def predict(self, X: List[List[Number]]) -> List[Number]:
        """
        Predict target values for X.

        Parameters
        ----------
        X : List of List[float]
            Design matrix (samples × features).

        Returns
        -------
        List[float]
            Predicted values.
        """
        if not self.coef_:
            raise RuntimeError("Model has not been fitted yet")
        if not X:
            return []
        # Linear part
        linear_part = matmul(X, [[c] for c in self.coef_])  # (samples × 1)
        return [row[0] + self.intercept_ for row in linear_part]

    def score(self, X: List[List[Number]], y: List[Number]) -> float:
        """
        Return the coefficient of determination R² of the prediction.

        Parameters
        ----------
        X : List of List[float]
            Test samples.
        y : List[float]
            True values.

        Returns
        -------
        float
            R² score.
        """
        y_pred = self.predict(X)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, y_pred))
        mean_y = sum(y) / len(y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)
        return 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0


# End of core.py

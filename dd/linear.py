"""Least squares in the two regimes.

With fewer features than samples there is one best fit. With more features
than samples infinitely many weight vectors fit the training data exactly;
the pseudo-inverse picks the one of smallest norm, which is also where
gradient descent started from zero ends up.
"""
import numpy as np


def min_norm_fit(X, y):
    """Least-squares weights; the minimum-norm interpolating solution when X has more columns than rows."""
    return np.linalg.pinv(X, rcond=1e-8) @ y        # directions with essentially no data in them are left at zero


def ridge_fit(X, y, lam: float):
    """argmin ||Xw - y||^2 + lam ||w||^2, computed in whichever of the two equivalent forms is smaller."""
    n, p = X.shape
    if p <= n:
        return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n), y)

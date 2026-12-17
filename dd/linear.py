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


def subset_risk(n: int, p: int, total: int, signal: float, noise: float, trials: int, rng, lam=None) -> float:
    """Simulated test risk of regression on the first p of `total` Gaussian features.

    The truth uses all `total` features with equal weight (squared norm `signal`)
    plus label noise of variance `noise`. A model that sees only p of them treats
    the rest as extra noise. Returns the mean squared error on fresh points.
    """
    beta = np.full(total, np.sqrt(signal / total))
    risks = []
    for _ in range(trials):
        X = rng.standard_normal((n, total))
        y = X @ beta + np.sqrt(noise) * rng.standard_normal(n)
        w = min_norm_fit(X[:, :p], y) if lam is None else ridge_fit(X[:, :p], y, lam)
        err = np.concatenate([w - beta[:p], -beta[p:]])            # error in the weight vector, unseen features included
        risks.append(err @ err + noise)                             # exact risk for standard normal inputs
    return float(np.mean(risks))

"""The exact expected risk of minimum-norm least squares on a subset of Gaussian
features (Belkin, Hsu, Xu, 2020, Theorem 1).

n samples, p of `total` features used, the truth spread evenly over all
features with squared norm `signal`, label noise variance `noise`.
"""
import math


def subset_risk(n: int, p: int, total: int, signal: float, noise: float) -> float:
    seen = signal * p / total            # squared norm of the part of the truth the model can represent
    unseen = signal - seen               # the rest acts as noise
    if p <= n - 2:
        return (unseen + noise) * (1 + p / (n - p - 1))
    if p >= n + 2:
        return seen * (1 - n / p) + (unseen + noise) * (1 + n / (p - n - 1))
    return math.inf                      # p within one of n: the expected risk is infinite


def null_risk(signal: float, noise: float) -> float:
    """Risk of predicting zero."""
    return signal + noise

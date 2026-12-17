"""Random-feature models: a fixed random hidden layer followed by least squares.
The number of random features plays the role of model size, and can be made
smaller or larger than the number of training points at will."""
import numpy as np

from .linear import min_norm_fit, ridge_fit


class RandomFeatures:
    """phi(x) = ReLU(W x + b) / sqrt(p), with W and b drawn once."""

    def __init__(self, dim: int, p: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((p, dim)) / np.sqrt(dim)
        self.b = rng.uniform(-1, 1, p)
        self.p = p

    def __call__(self, X):
        return np.maximum(X @ self.W.T + self.b, 0.0) / np.sqrt(self.p)


def one_hot(y, classes: int):
    out = np.zeros((len(y), classes))
    out[np.arange(len(y)), y] = 1.0
    return out

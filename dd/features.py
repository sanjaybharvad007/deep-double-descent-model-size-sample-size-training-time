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


def fit_classifier(X_train, y_train, X_test, y_test, p: int, classes: int, seed: int = 0, lam=None) -> dict:
    """Regress one-hot labels on p random features; classify by the largest output.
    Returns train and test error rates, test squared error, and the norm of the weights."""
    phi = RandomFeatures(X_train.shape[1], p, seed)
    A, B = phi(X_train), phi(X_test)
    T = one_hot(y_train, classes)
    W = min_norm_fit(A, T) if lam is None else ridge_fit(A, T, lam)
    return {"train_error": float(np.mean((A @ W).argmax(1) != y_train)), "test_error": float(np.mean((B @ W).argmax(1) != y_test)),
            "test_mse": float(np.mean((B @ W - one_hot(y_test, classes)) ** 2)), "weight_norm": float(np.linalg.norm(W)), "outputs": B @ W}


def ensemble_error(X_train, y_train, X_test, y_test, p: int, classes: int, members: int, seed: int = 0) -> float:
    """Average the outputs of several independent random-feature models of the same size."""
    total = sum(fit_classifier(X_train, y_train, X_test, y_test, p, classes, seed * 1000 + m)["outputs"] for m in range(members))
    return float(np.mean(total.argmax(1) != y_test))

"""The scikit-learn digits, with optional wrong labels."""
import numpy as np


def digits(n_train: int, label_noise: float = 0.0, seed: int = 0):
    """Returns (X_train, y_train, X_test, y_test, clean training labels). A share
    `label_noise` of the training labels is replaced by a different, random digit.
    Test labels are always correct."""
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = (X - X.mean()) / X.std()                               # one global shift and scale, so random features are neither dead nor linear
    if n_train > 1297:
        raise ValueError("at most 1,297 training images")
    fixed = np.random.default_rng(20240).permutation(len(X))    # the same 500 test images whatever the seed
    te, pool = fixed[:500], fixed[500:]
    rng = np.random.default_rng(seed)
    tr = rng.permutation(pool)[:n_train]
    y_train = y[tr].copy()
    flip = rng.random(n_train) < label_noise
    y_train[flip] = (y_train[flip] + rng.integers(1, 10, flip.sum())) % 10
    return X[tr], y_train, X[te], y[te], y[tr]

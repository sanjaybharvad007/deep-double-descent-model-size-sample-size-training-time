"""Random-feature models: a fixed random hidden layer followed by least squares.
The number of random features plays the role of model size, and can be made
smaller or larger than the number of training points at will."""
import numpy as np

from .linear import min_norm_fit, ridge_fit


class RandomFeatures:
    """phi(x) = ReLU(W x + b) / sqrt(p), with W and b drawn once."""

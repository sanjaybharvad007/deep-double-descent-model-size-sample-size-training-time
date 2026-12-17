import math

import numpy as np
import pytest

from dd import linear, theory

RNG = np.random.default_rng(0)


def test_below_the_threshold_it_is_ordinary_least_squares():
    X, y = RNG.standard_normal((50, 8)), RNG.standard_normal(50)
    np.testing.assert_allclose(linear.min_norm_fit(X, y), np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)


def test_above_the_threshold_it_fits_exactly_with_the_smallest_norm():
    X, y = RNG.standard_normal((10, 40)), RNG.standard_normal(10)
    w = linear.min_norm_fit(X, y)
    np.testing.assert_allclose(X @ w, y, atol=1e-9)
    null = np.linalg.svd(X)[2][10:]                               # directions that do not change the fit
    for _ in range(5):
        other = w + null.T @ RNG.standard_normal(30)
        np.testing.assert_allclose(X @ other, y, atol=1e-8)
        assert np.linalg.norm(other) > np.linalg.norm(w)
    np.testing.assert_allclose(null @ w, 0, atol=1e-9)            # no component outside the span of the data

import math

import numpy as np
import pytest

from dd import linear, theory

RNG = np.random.default_rng(0)


def test_below_the_threshold_it_is_ordinary_least_squares():
    X, y = RNG.standard_normal((50, 8)), RNG.standard_normal(50)
    np.testing.assert_allclose(linear.min_norm_fit(X, y), np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)

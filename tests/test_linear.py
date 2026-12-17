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


@pytest.mark.parametrize("shape", [(30, 8), (8, 30)])
def test_ridge_forms_agree_and_tend_to_the_min_norm_solution(shape):
    X, y = RNG.standard_normal(shape), RNG.standard_normal(shape[0])
    n, p = shape
    direct = np.linalg.solve(X.T @ X + 0.3 * np.eye(p), X.T @ y)
    np.testing.assert_allclose(linear.ridge_fit(X, y, 0.3), direct, atol=1e-9)
    np.testing.assert_allclose(linear.ridge_fit(X, y, 1e-9), linear.min_norm_fit(X, y), atol=1e-5)
    norms = [np.linalg.norm(linear.ridge_fit(X, y, lam)) for lam in (0.01, 1.0, 100.0)]
    assert norms[0] > norms[1] > norms[2]


@pytest.mark.parametrize("p", [5, 20, 30, 50, 80, 150])
@pytest.mark.parametrize("noise", [0.0, 0.5])
def test_simulation_matches_the_formula(p, noise):
    sim = linear.subset_risk(40, p, 150, 1.0, noise, 1500, np.random.default_rng(p))
    assert sim == pytest.approx(theory.subset_risk(40, p, 150, 1.0, noise), rel=0.08)


def test_the_formula_has_a_pole_at_the_threshold_and_sane_limits():
    assert all(math.isinf(theory.subset_risk(40, p, 150, 1.0, 0.1)) for p in (39, 40, 41))
    assert theory.subset_risk(40, 38, 150, 1.0, 0.1) > 10 * theory.subset_risk(40, 20, 150, 1.0, 0.1)
    assert theory.subset_risk(40, 42, 150, 1.0, 0.1) > 10 * theory.subset_risk(40, 150, 150, 1.0, 0.1)
    assert theory.subset_risk(10_000, 150, 150, 1.0, 0.1) == pytest.approx(0.1, rel=0.02)       # plenty of data: only the noise is left
    assert theory.null_risk(1.0, 0.1) == 1.1


def test_a_full_model_with_enough_clean_data_is_exact():
    assert linear.subset_risk(60, 30, 30, 1.0, 0.0, 20, RNG) < 1e-18


def test_the_largest_model_beats_the_best_small_one_when_the_signal_is_spread_out():
    risks = [theory.subset_risk(40, p, 400, 1.0, 0.05) for p in range(1, 401)]
    best_small = min(risks[:38])
    assert risks[-1] < best_small                                 # the second descent goes lower than the first


def test_ridge_removes_the_peak():
    rng = np.random.default_rng(1)
    peak = linear.subset_risk(40, 40, 150, 1.0, 0.1, 300, rng)
    tamed = linear.subset_risk(40, 40, 150, 1.0, 0.1, 300, rng, lam=5.0)
    assert peak > 10 * tamed and tamed < 2.0


def test_more_data_can_hurt():
    by_n = {n: theory.subset_risk(n, 40, 150, 1.0, 0.1) for n in (20, 38, 80)}
    assert by_n[38] > 5 * by_n[20] and by_n[80] < by_n[20]

import numpy as np
import pytest

from dd import data, features, nets

XA, YA, XB, YB, CLEAN = data.digits(200, label_noise=0.2, seed=0)


def test_label_noise_corrupts_the_requested_share_of_training_labels_only():
    assert np.mean(YA != CLEAN) == pytest.approx(0.2, abs=0.06)
    xa, ya, xb, yb, clean = data.digits(200, 0.0, seed=0)
    assert np.array_equal(ya, clean) and np.array_equal(yb, YB) and np.array_equal(xa, XA)
    assert len(XB) == 500 and XA.shape == (200, 64)
    other = data.digits(200, 0.2, seed=7)
    assert np.array_equal(other[2], XB) and np.array_equal(other[3], YB) and not np.array_equal(other[0], XA)      # same test set, different training set
    with pytest.raises(ValueError):
        data.digits(1500)


def test_training_and_test_images_never_overlap():
    big = data.digits(1297, seed=3)
    rows = {r.tobytes() for r in big[0]}
    assert sum(r.tobytes() in rows for r in big[2]) <= 3              # the data contain a few duplicate images


def test_random_features_are_fixed_non_negative_and_not_degenerate():
    phi = features.RandomFeatures(64, 300, seed=1)
    A = phi(XA)
    assert A.shape == (200, 300) and A.min() >= 0
    assert np.array_equal(A, features.RandomFeatures(64, 300, seed=1)(XA))
    assert not np.array_equal(A, features.RandomFeatures(64, 300, seed=2)(XA))
    assert np.linalg.matrix_rank(A) == 200                            # enough features: the training points are linearly independent
    assert 0.2 < (A > 0).mean() < 0.8                                 # neither dead nor always on


def test_one_hot():
    assert features.one_hot(np.array([2, 0]), 3).tolist() == [[0, 0, 1], [1, 0, 0]]


def test_enough_features_fit_even_the_wrong_labels():
    assert features.fit_classifier(XA, YA, XB, YB, 400, 10)["train_error"] == 0.0
    assert features.fit_classifier(XA, YA, XB, YB, 40, 10)["train_error"] > 0.05


def test_test_error_peaks_where_features_equal_training_points():
    err = {p: np.mean([features.fit_classifier(XA, YA, XB, YB, p, 10, s)["test_error"] for s in range(4)]) for p in (60, 200, 2000)}
    assert err[200] > 1.5 * err[60] and err[200] > 1.5 * err[2000]
    norm = {p: features.fit_classifier(XA, YA, XB, YB, p, 10)["weight_norm"] for p in (60, 200, 2000)}
    assert norm[200] > 3 * norm[60] and norm[200] > 3 * norm[2000]    # the peak is where the weights blow up


def test_ridge_and_ensembling_both_lower_the_peak():
    plain = np.mean([features.fit_classifier(XA, YA, XB, YB, 200, 10, s)["test_error"] for s in range(4)])
    ridge = np.mean([features.fit_classifier(XA, YA, XB, YB, 200, 10, s, lam=0.1)["test_error"] for s in range(4)])
    assert ridge < 0.7 * plain
    assert features.ensemble_error(XA, YA, XB, YB, 200, 10, members=8) < 0.9 * plain


def test_a_wide_network_fits_the_noisy_labels_and_a_tiny_one_cannot():
    wide = nets.train(XA, YA, XB, YB, 128, steps=800)
    tiny = nets.train(XA, YA, XB, YB, 1, steps=800)
    assert wide["train_error"] == 0.0 and tiny["train_error"] > 0.5
    assert wide["parameters"] == 64 * 128 + 128 + 128 * 10 + 10 and wide["test_error"] < 0.5


def test_training_curve_is_recorded_and_runs_are_reproducible():
    a = nets.train(XA, YA, XB, YB, 16, steps=200, record_every=100)
    b = nets.train(XA, YA, XB, YB, 16, steps=200, record_every=100)
    assert [c["step"] for c in a["curve"]] == [1, 2, 5, 10, 20, 50, 100, 200]
    assert a["test_error"] == b["test_error"] and a["curve"][-1]["train_error"] == a["train_error"]
    assert nets.train(XA, YA, XB, YB, 16, steps=200, seed=1)["train_loss"] != a["train_loss"]


def test_log_spaced_sizes():
    sizes = nets.log_spaced(1, 1000, 10)
    assert sizes[0] == 1 and sizes[-1] == 1000 and sizes == sorted(set(sizes))


def test_bias_and_variance_add_up_and_variance_peaks_at_the_threshold():
    make = lambda i: data.digits(200, 0.1, seed=50 + i)[:4]
    at = {p: features.bias_variance(make, p, 10, draws=8) for p in (40, 200, 2000)}
    for r in at.values():
        assert r["mse"] == pytest.approx(r["bias2"] + r["variance"], rel=1e-9)
    assert at[200]["variance"] > 10 * at[40]["variance"] and at[200]["variance"] > 10 * at[2000]["variance"]
    assert at[2000]["bias2"] < at[40]["bias2"]                        # bias only ever goes down with size

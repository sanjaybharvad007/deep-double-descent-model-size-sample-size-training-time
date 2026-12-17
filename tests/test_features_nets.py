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

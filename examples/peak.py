"""See the peak in ten lines: fit digits with more and more random features.

    python3 examples/peak.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from dd import data, features  # noqa: E402

x_train, y_train, x_test, y_test, _ = data.digits(n_train=300, label_noise=0.1)
print("300 training images, 10% of their labels wrong\n\nfeatures   train error   test error   size of the weights")
for p in (30, 100, 200, 270, 300, 330, 400, 600, 1500, 6000):
    r = features.fit_classifier(x_train, y_train, x_test, y_test, p, classes=10)
    bar = "#" * int(60 * r["test_error"])
    print(f"{p:8,d}   {100 * r['train_error']:10.1f}%   {100 * r['test_error']:9.1f}%   {r['weight_norm']:10.1f}   {bar}")

"""The exact expected risk of minimum-norm least squares on a subset of Gaussian
features (Belkin, Hsu, Xu, 2020, Theorem 1).

n samples, p of `total` features used, the truth spread evenly over all
features with squared norm `signal`, label noise variance `noise`.
"""
import math

"""Run every experiment and write results/results.json.

    python3 experiments/run_all.py            # about ten minutes on two cores
    python3 experiments/run_all.py --quick    # under a minute, for CI
"""
import argparse
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dd import data, features, linear, nets, theory  # noqa: E402

N, TOTAL, SIGNAL = 40, 200, 1.0            # the linear problem: 40 samples, truth spread over 200 features
N_TRAIN = 300                              # the digits problems


def _init():
    import torch
    torch.set_num_threads(1)


def _mlp(job):
    job = dict(job)
    noise, seed = job.pop("noise"), job["seed"]
    xa, ya, xb, yb, _ = data.digits(N_TRAIN, noise, seed)
    out = nets.train(xa, ya, xb, yb, **job)
    out["noise"] = noise
    return out


def linear_curves(trials, rng):
    grid = sorted(set(list(range(2, 37, 3)) + [36, 37, 38, 42, 43, 44, 46, 50, 55, 60, 70, 80, 100, 120, 150, 200]))
    out = {"n": N, "total": TOTAL, "null_risk": theory.null_risk(SIGNAL, 0.1), "curves": []}
    for noise in (0.0, 0.1, 0.5):
        out["curves"].append({"noise": noise, "p": grid, "simulated": [linear.subset_risk(N, p, TOTAL, SIGNAL, noise, trials, rng) for p in grid],
                              "theory": [theory.subset_risk(N, p, TOTAL, SIGNAL, noise) for p in grid]})
    dense = list(range(1, TOTAL + 1))
    out["theory_dense"] = {"p": dense, "risk": [theory.subset_risk(N, p, TOTAL, SIGNAL, 0.1) if abs(p - N) > 1 else None for p in dense]}
    return out


def ridge_curves(trials, rng):
    grid = [5, 10, 20, 30, 36, 40, 44, 50, 60, 80, 120, 200]
    lams = [0.01, 0.1, 1.0, 10.0, 100.0]
    table = {lam: [linear.subset_risk(N, p, TOTAL, SIGNAL, 0.1, trials, rng, lam=lam) for p in grid] for lam in lams}
    plain = [linear.subset_risk(N, p, TOTAL, SIGNAL, 0.1, trials, rng) for p in grid]
    best = [min(table[lam][i] for lam in lams) for i in range(len(grid))]
    best_lam = [min(lams, key=lambda lam: table[lam][i]) for i in range(len(grid))]
    return {"p": grid, "no penalty": plain, "by_penalty": {f"{lam:g}": v for lam, v in table.items()}, "best penalty at each size": best, "best_penalty": best_lam}

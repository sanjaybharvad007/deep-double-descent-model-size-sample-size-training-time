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


def sample_wise(trials, rng):
    p = 40
    ns = [5, 10, 20, 30, 36, 38, 42, 44, 50, 60, 80, 120, 160, 240]
    return {"p": p, "n": ns, "theory": [theory.subset_risk(n, p, TOTAL, SIGNAL, 0.1) for n in ns],
            "simulated": [linear.subset_risk(n, p, TOTAL, SIGNAL, 0.1, trials, rng) for n in ns],
            "ridge": [linear.subset_risk(n, p, TOTAL, SIGNAL, 0.1, trials, rng, lam=10.0) for n in ns]}


def random_features(seeds, quick):
    sizes = [20, 100, 300, 1000] if quick else sorted(set(nets.log_spaced(10, 6000, 22) + [200, 240, 270, 285, 300, 315, 330, 360, 420]))
    out = {"n_train": N_TRAIN, "p": sizes, "by_noise": [], "by_n": [], "fixes": {}}
    for noise in (0.0, 0.1, 0.2):
        rows = {k: [] for k in ("train_error", "test_error", "test_mse", "weight_norm")}
        for p in sizes:
            runs = [features.fit_classifier(*data.digits(N_TRAIN, noise, s)[:4], p, 10, s) for s in range(seeds)]
            for k in rows:
                rows[k].append(float(np.mean([r[k] for r in runs])))
        out["by_noise"].append(dict(noise=noise, **rows))
    for n in ((150, 300) if quick else (150, 300, 600)):
        out["by_n"].append({"n_train": n, "test_error": [float(np.mean([features.fit_classifier(*data.digits(n, 0.1, s)[:4], p, 10, s)["test_error"] for s in range(seeds)])) for p in sizes]})
    for label, kw in (("no penalty", {}), ("ridge penalty 0.001", {"lam": 1e-3}), ("ridge penalty 0.1", {"lam": 0.1})):
        out["fixes"][label] = [float(np.mean([features.fit_classifier(*data.digits(N_TRAIN, 0.1, s)[:4], p, 10, s, **kw)["test_error"] for s in range(seeds)])) for p in sizes]
    out["fixes"]["average of 10 models"] = [float(np.mean([features.ensemble_error(*data.digits(N_TRAIN, 0.1, s)[:4], p, 10, 3 if quick else 10, s) for s in range(max(1, seeds // 2))])) for p in sizes]
    return out


def decomposition(quick):
    """Why the peak: bias and variance of random-feature models as they grow."""
    sizes = [20, 300, 1000] if quick else [10, 30, 100, 200, 270, 300, 330, 400, 600, 1000, 3000, 6000]
    make = lambda i: data.digits(N_TRAIN, 0.1, seed=1000 + i)[:4]
    return [dict(p=p, **features.bias_variance(make, p, 10, 5 if quick else 20)) for p in sizes]


def networks(pool, seeds, quick):
    widths = [2, 8, 64] if quick else [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 64, 128, 256, 512, 1024]
    steps = 300 if quick else 4000
    out = {"widths": widths, "steps": steps, "by_noise": []}
    for noise in (0.0, 0.2):
        jobs = [dict(noise=noise, width=w, steps=steps, seed=s) for w in widths for s in range(seeds)]
        runs = pool.map(_mlp, jobs, chunksize=1)
        row = {"noise": noise, "parameters": [runs[i * seeds]["parameters"] for i in range(len(widths))]}
        for k in ("train_error", "test_error", "train_loss"):
            row[k] = [float(np.mean([r[k] for r in runs[i * seeds:(i + 1) * seeds]])) for i in range(len(widths))]
        out["by_noise"].append(row)
    # the same sweep stopped early, and with weight decay
    jobs = [dict(noise=0.2, width=w, steps=steps // 20, seed=s) for w in widths for s in range(seeds)]
    runs = pool.map(_mlp, jobs, chunksize=1)
    out["stopped_early"] = [float(np.mean([r["test_error"] for r in runs[i * seeds:(i + 1) * seeds]])) for i in range(len(widths))]
    return out


def epochs(pool, seeds, quick):
    steps = 400 if quick else 20000
    widths = [8, 64] if quick else [8, 32, 128, 512]
    out = []
    for noise in (0.0, 0.2):
        jobs = [dict(noise=noise, width=w, steps=steps, seed=s, record_every=max(100, steps // 80), lr=3e-3) for w in widths for s in range(seeds)]
        runs = pool.map(_mlp, jobs, chunksize=1)
        for i, w in enumerate(widths):
            group = runs[i * seeds:(i + 1) * seeds]
            test = np.mean([[c["test_error"] for c in r["curve"]] for r in group], axis=0)
            train = np.mean([[c["train_error"] for c in r["curve"]] for r in group], axis=0)
            out.append({"noise": noise, "width": w, "step": [c["step"] for c in group[0]["curve"]], "test_error": test.tolist(), "train_error": train.tolist(),
                        "best": float(test.min()), "best_step": int(group[0]["curve"][int(test.argmin())]["step"]), "final": float(test[-1])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    q = args.quick
    rng = np.random.default_rng(0)
    trials, seeds = (40, 1) if q else (2000, 5)
    t0 = time.time()
    res = {}
    stamp = lambda label: print(f"{label}: {time.time() - t0:.0f} s", flush=True)
    res["linear"] = linear_curves(trials, rng); stamp("linear")
    res["ridge"] = ridge_curves(trials // 2, rng); stamp("ridge")
    res["sample_wise"] = sample_wise(trials // 2, rng); stamp("sample-wise")
    res["random_features"] = random_features(seeds, q); stamp("random features")
    res["decomposition"] = decomposition(q); stamp("bias and variance")
    with Pool(2, initializer=_init) as pool:
        res["networks"] = networks(pool, 1 if q else 3, q); stamp("networks")
        res["epochs"] = epochs(pool, 1 if q else 3, q); stamp("epochs")
    res["seconds"] = time.time() - t0
    pathlib.Path(args.out).write_text(json.dumps(res))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

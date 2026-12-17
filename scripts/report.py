"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def threshold(ax, x, label, y=0.93):
    ax.axvline(x, color=INK, lw=1, ls=":")
    ax.text(x, y, f" {label}", fontsize=8.5, transform=ax.get_xaxis_transform())


def fig_linear():
    d = R["linear"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    dense = d["theory_dense"]
    axes[0].plot(dense["p"], [v if v is not None else np.nan for v in dense["risk"]], color=BLUE, lw=2, label="exact formula")
    c = next(c for c in d["curves"] if c["noise"] == 0.1)
    axes[0].scatter(c["p"], c["simulated"], s=28, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3, label="simulation")
    axes[0].axhline(d["null_risk"], color=MUTED, lw=1)
    axes[0].text(0.99, d["null_risk"] * 1.08, "predicting zero", fontsize=8.5, color=MUTED, ha="right", transform=axes[0].get_yaxis_transform())
    threshold(axes[0], d["n"], "features = samples")
    axes[0].set_yscale("log"); axes[0].set_ylim(0.5, 300)
    axes[0].set_xlabel(f"features used by the model (of {d['total']}; {d['n']} training samples)")
    axes[0].set_ylabel("test error")
    axes[0].set_title("Linear regression: two descents")
    axes[0].legend(loc="upper right")
    for c, color in zip(d["curves"], (AQUA, BLUE, ORANGE)):
        axes[1].plot(c["p"], c["simulated"], color=color, lw=2, marker="o", ms=4, mec="white", label=f"label noise variance {c['noise']:g}")
    threshold(axes[1], d["n"], "features = samples")
    axes[1].set_yscale("log"); axes[1].set_ylim(0.3, 300)
    axes[1].set_xlabel("features used by the model")
    axes[1].set_title("More label noise, taller peak")
    axes[1].legend(loc="upper right")
    save(fig, "fig1_linear.png")


def fig_ridge_samples():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    d = R["ridge"]
    x = [str(p) for p in d["p"]]
    axes[0].plot(x, d["no penalty"], color=ORANGE, lw=2, marker="o", ms=4, mec="white", label="no penalty")
    for lam, color in (("0.1", YELLOW), ("10", AQUA)):
        axes[0].plot(x, d["by_penalty"][lam], color=color, lw=2, marker="o", ms=4, mec="white", label=f"ridge penalty {lam}")
    axes[0].plot(x, d["best penalty at each size"], color=BLUE, lw=2.6, marker="o", ms=4, mec="white", label="best penalty at each size")
    axes[0].set_yscale("log"); axes[0].set_ylim(0.5, 300)
    axes[0].set_xlabel("features used by the model (40 samples)")
    axes[0].set_ylabel("test error")
    axes[0].set_title("Regularisation removes the peak")
    axes[0].legend(loc="upper right", fontsize=8.5)
    s = R["sample_wise"]
    x = [str(n) for n in s["n"]]
    axes[1].plot(x, s["simulated"], color=ORANGE, lw=2, marker="o", ms=4, mec="white", label="no penalty")
    axes[1].plot(x, s["ridge"], color=BLUE, lw=2, marker="o", ms=4, mec="white", label="ridge penalty 10")
    axes[1].set_yscale("log"); axes[1].set_ylim(0.5, 300)
    axes[1].set_xlabel(f"training samples (the model has {s['p']} features)")
    axes[1].set_title("More data can make a model worse")
    axes[1].legend(loc="upper right", fontsize=8.5)
    save(fig, "fig2_ridge_and_samples.png")


def fig_random_features():
    d = R["random_features"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for row, color in zip(d["by_noise"], (AQUA, BLUE, ORANGE)):
        axes[0].plot(d["p"], [100 * v for v in row["test_error"]], color=color, lw=2, marker="o", ms=3.5, mec="white", label=f"{100 * row['noise']:.0f}% of training labels wrong")
    threshold(axes[0], d["n_train"], "features = images")
    axes[0].set_title("Random features on digits")
    axes[0].set_ylabel("test error, percent")
    for row, color in zip(d["by_n"], (YELLOW, BLUE, INK)):
        axes[1].plot(d["p"], [100 * v for v in row["test_error"]], color=color, lw=2, marker="o", ms=3.5, mec="white", label=f"{row['n_train']} training images")
    axes[1].set_title("The peak follows the number of images")
    for label, color in (("no penalty", ORANGE), ("average of 10 models", YELLOW), ("ridge penalty 0.001", AQUA), ("ridge penalty 0.1", BLUE)):
        axes[2].plot(d["p"], [100 * v for v in d["fixes"][label]], color=color, lw=2, marker="o", ms=3.5, mec="white", label=label)
    axes[2].set_title("Two ways to flatten it")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("random features")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5, ncol=2)
    save(fig, "fig3_random_features.png")


def fig_decomposition():
    rows = R["decomposition"]
    p = [r["p"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(p, [r["bias2"] for r in rows], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="bias squared: the average model is wrong")
    ax.plot(p, [r["variance"] for r in rows], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="variance: models disagree with each other")
    ax.plot(p, [r["mse"] for r in rows], color=INK, lw=1.5, ls=":", label="total squared error")
    threshold(ax, R["random_features"]["n_train"], "features = images")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("random features")
    ax.set_ylabel("squared error per output")
    ax.set_title("The peak is all variance")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    save(fig, "fig5_bias_variance.png")


def fig_networks():
    d = R["networks"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for row, color in zip(d["by_noise"], (AQUA, ORANGE)):
        label = f"{100 * row['noise']:.0f}% of labels wrong"
        axes[0].plot(d["widths"], [100 * v for v in row["test_error"]], color=color, lw=2, marker="o", ms=4, mec="white", label=f"test, {label}")
        axes[0].plot(d["widths"], [100 * v for v in row["train_error"]], color=color, lw=1.5, ls="--", label=f"training, {label}")
    axes[0].plot(d["widths"], [100 * v for v in d["stopped_early"]], color=BLUE, lw=2, marker="o", ms=4, mec="white", label=f"test, 20% wrong, stopped at {d['steps'] // 20} steps")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("hidden units")
    axes[0].set_ylabel("error, percent")
    axes[0].set_title(f"A neural network: error against width ({d['steps']:,} steps)")
    axes[0].legend(loc="upper right", fontsize=8)
    colors = {8: YELLOW, 32: AQUA, 128: BLUE, 512: INK}
    for row in R["epochs"]:
        if row["noise"] == 0.2:
            axes[1].plot(row["step"], [100 * v for v in row["test_error"]], color=colors.get(row["width"], REF), lw=2, label=f"{row['width']} hidden units")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("training steps")
    axes[1].set_title("Error against training time (20% of labels wrong)")
    axes[1].set_ylabel("test error, percent")
    axes[1].legend(loc="upper right", fontsize=8.5)
    save(fig, "fig4_networks.png")

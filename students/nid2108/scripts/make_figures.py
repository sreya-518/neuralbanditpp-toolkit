"""Extension figures, from the final evaluation runs (test seeds 0-19).

Usage:  python scripts/make_figures.py
Needs:  results/raw/test_{abrupt,gradual}/  (python scripts/run_experiment.py experiments/test_*.yaml)
Writes: results/figures/drift_accuracy.pdf   rolling accuracy around the drifts, abrupt and gradual streams
        results/figures/saturation.pdf hidden-unit saturation of the lambda = 1 models, NB2 vs NB2+addon
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nbandit.metrics import rolling_accuracy
from nbandit.runner import RESULTS_DIR, load_results
from nbandit.data import PROJECT_ROOT

FIG = PROJECT_ROOT / "results" / "figures"
# categorical slots 1-3 of the reference palette (blue, orange, aqua), fixed per entity
COLORS = {"NB2+addon": "#2a78d6", "NB2": "#eb6834", "Banditron": "#1baf7a"}
NAMES = {"NB2+addon": "NB2 + re-learning (ours)", "NB2": "NB2 (original)", "Banditron": "Banditron"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def mean_rolling(exp, label, window=10_000, step=5_000):
    R, _ = load_results(exp, label)
    curves = []
    for r in R:
        ends, acc = rolling_accuracy(r, window=window)
        curves.append(acc[::step])
    return ends[::step], 100 * np.mean(curves, axis=0)


def drift_lines(ax, drifts, transition=0):
    for d in drifts:
        ax.axvline(d / 1e6, color=MUTED, lw=0.7, ls=(0, (3, 3)), zorder=0)
        if transition:
            ax.axvspan(d / 1e6, (d + transition) / 1e6, color=GRID, alpha=0.7, lw=0, zorder=0)


def accuracy_figure():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharey=True)
    drifts = [500_000, 1_000_000, 1_500_000, 2_000_000]
    for ax, (exp, title, trans) in zip(axes, [("test_abrupt", "Abrupt drift (the paper's setting)", 0),
                                              ("test_gradual", "Gradual drift (100k-step phase-in)", 100_000)]):
        drift_lines(ax, drifts, trans)
        for lab in ["Banditron", "NB2", "NB2+addon"]:
            x, y = mean_rolling(exp, lab)
            ax.plot(x / 1e6, y, color=COLORS[lab], label=NAMES[lab], lw=1.0 if lab == "Banditron" else 1.4)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Step (millions)")
        ax.set_xlim(0, 2.5)
        ax.set_ylim(20, 85)
    axes[0].set_ylabel("Accuracy, trailing 10k steps (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "drift_accuracy.pdf")
    fig.savefig(FIG / "drift_accuracy.png", dpi=200)
    plt.close(fig)


def saturation_figure():
    """(a) share of saturated hidden units, (b) mean |output weight|, for the lambda = 1 models (the ones EXP3
    favors), abrupt stream, mean over 20 seeds. The add-on resets (b) at each alarm but leaves (a) untouched."""
    fig, axes = plt.subplots(2, 1, figsize=(3.33, 3.1), sharex=True)
    for ax in axes:
        drift_lines(ax, [500_000, 1_000_000, 1_500_000, 2_000_000])
    for lab in ["NB2", "NB2+addon"]:
        _, runs = load_results("test_abrupt", lab)
        lr1 = runs[0]["models"][:, 1] == 1.0
        for ax, key, scale in [(axes[0], "saturation", 100), (axes[1], "w2_mean_abs", 1)]:
            v = np.stack([r[key][:, lr1].mean(axis=1) for r in runs])  # (seeds, checkpoints)
            x = np.arange(v.shape[1]) * (2_500_000 / v.shape[1])
            ax.plot(x / 1e6, scale * v.mean(axis=0), color=COLORS[lab], label=NAMES[lab])
    axes[0].set_ylabel("Saturated hidden\nunits (%)")
    axes[0].set_title("(a) Hidden layer: not reset", loc="left", color=INK)
    axes[1].set_ylabel("Mean |output weight|")
    axes[1].set_title("(b) Output layer: reset at each alarm", loc="left", color=INK)
    axes[1].set_xlabel("Step (millions)")
    axes[1].set_xlim(0, 2.5)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "saturation.pdf")
    fig.savefig(FIG / "saturation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    style()
    accuracy_figure()
    saturation_figure()
    print("wrote", FIG / "drift_accuracy.pdf", FIG / "saturation.pdf")

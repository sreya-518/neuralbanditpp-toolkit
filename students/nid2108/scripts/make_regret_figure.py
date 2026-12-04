"""Cumulative regret in the layout of the paper's Figure 1, for a side-by-side check of the reproduction.

Usage:  python scripts/make_regret_figure.py
Needs:  results/raw/{stationary,nonstationary}/  (reproduction, seeds 0-9, as the paper averages 10 runs)
        results/raw/test_abrupt/                 (final evaluation, seeds 0-19)
Writes: results/figures/regret_vs_paper.{pdf,png}   left: stationary, right: non-stationary; same algorithms,
                                                    axes (0-2M regret, 0-2.5M steps) and Random line as Figure 1
        results/figures/regret_addon.{pdf,png}      abrupt stream: NB1/NB2/NB3 with and without the add-on
Also prints the final cumulative regret (mean over seeds) for each curve.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nbandit.data import PROJECT_ROOT
from nbandit.runner import load_results

FIG = PROJECT_ROOT / "results" / "figures"
REF = 0.93          # offline reference accuracy, as in the paper
K = 7
STEP = 5_000        # plot resolution
DRIFTS = [500_000, 1_000_000, 1_500_000, 2_000_000]
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"
COLORS = {"NB1": "#7a5cc7", "NB2": "#eb6834", "NB3": "#d4a017", "Banditron": "#1baf7a",
          "LinUCB": "#2a78d6", "CTS": "#8fb8ea", "Random": "#9a9a9a"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.3, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def regret_curve(exp, label):
    R, _ = load_results(exp, label)
    t = np.arange(1, R.shape[1] + 1)
    reg = REF * t - np.cumsum(R, axis=1)
    return t[STEP - 1::STEP], reg[:, STEP - 1::STEP].mean(0), reg[:, -1]


def random_line(ax, T=2_500_000):
    x = np.array([0, T])
    ax.plot(x / 1e6, (REF - 1 / K) * x, color=COLORS["Random"], ls=":", lw=1.0, label="Random")


def finish(ax, title):
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Time step (millions)")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 2.0e6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))


def reproduction_figure():
    algos = ["Banditron", "LinUCB", "CTS", "NB1", "NB2", "NB3"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    print("Reproduction, final cumulative regret (mean of 10 seeds):")
    for ax, (exp, title) in zip(axes, [("stationary", "Stationary"), ("nonstationary", "Non-stationary (cycle every 500k)")]):
        if exp == "nonstationary":
            for d in DRIFTS:
                ax.axvline(d / 1e6, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=0)
        random_line(ax)
        for a in algos:
            x, y, final = regret_curve(exp, a)
            ax.plot(x / 1e6, y, color=COLORS[a], label=a, ls="--" if a == "NB1" else "-")
            print(f"  {exp:14s} {a:10s} {final.mean() / 1e3:7.0f}k")
        finish(ax, title)
    axes[0].set_ylabel("Cumulative regret (vs 93% reference)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"regret_vs_paper.{ext}", dpi=200)
    plt.close(fig)


def addon_figure():
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for d in DRIFTS:
        ax.axvline(d / 1e6, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=0)
    print("Abrupt stream (test seeds 0-19), final cumulative regret:")
    for m in ["NB1", "NB2", "NB3"]:
        for lab, ls in [(m, "--"), (m + "+addon", "-")]:
            x, y, final = regret_curve("test_abrupt", lab)
            ax.plot(x / 1e6, y, color=COLORS[m], ls=ls, label=lab.replace("+addon", " + re-learning"))
            print(f"  {lab:10s} {final.mean() / 1e3:7.0f}k")
    finish(ax, "Abrupt drift: original (dashed) vs re-learning (solid)")
    ax.set_ylim(0, 1.2e6)
    ax.set_ylabel("Cumulative regret (vs 93% reference)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"regret_addon.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    style()
    reproduction_figure()
    addon_figure()

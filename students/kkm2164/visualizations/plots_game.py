"""
plots_game.py
Figure for the regime-switching game, built from the logs written by run_game.py.

  figures/game_regret.{pdf,png}   left: cumulative pseudo-regret   right: moving-average rate of playing the best arm
                                  (dotted lines = regime changes; lines are means over runs, bands are +-1 std)

Usage
  python plots_game.py --steps 300000 --drift_every 25000
  python plots_game.py --steps 300000 --drift_every 25000 --dwell random
"""
import argparse
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42            # embed TrueType fonts (ACM does not accept Type 3)
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from visualizations.plots import AXIS, GRID, INK, INK2, MUTED, fmt_count, style_axes

SERIES = [  # (key, label, colour, linestyle, linewidth)
    ("nb2", "NeuralBandit2", "#eb6834", "-", 1.9),
    ("nb2_reset", "NB2 + reset on alarm", "#0e9aa7", "-", 1.9),
    ("nb2_cpm", "NB2 + memory", "#7a4fc9", "-", 1.9),
    ("nb2_cpm_F1", "NB2 + memory + fresh spawn (ours)", "#2a78d6", "-", 2.2),
    ("nb2_oracle_cpm_F1", "oracle change points (ceiling)", "#0b0b0b", (0, (5, 2)), 1.5),
]


def load(results, algo, T, every, dwell):
    return [np.load(f) for f in sorted(glob.glob(os.path.join(results, f"{algo}_game-{dwell}_e{every}_T{T}_run*.npz")))]


def curves(runs, T, window):
    stride = max(1, T // 600)
    pts = np.arange(stride, T + 1, stride)
    reg, opt = [], []
    for d in runs:
        cum = np.cumsum(d["regret"].astype(np.float64))
        c_opt = np.concatenate([[0], np.cumsum(d["optimal"].astype(np.float64))])
        reg.append(np.concatenate([[0], cum[pts - 1]]))
        ma = (c_opt[pts] - c_opt[np.maximum(pts - window, 0)]) / window
        opt.append(np.where(pts >= window, ma, np.nan))
    return np.concatenate([[0], pts]), np.array(reg), pts, np.array(opt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--drift_every", type=int, default=25_000)
    p.add_argument("--dwell", default="fixed")
    p.add_argument("--results", default="results_game")
    p.add_argument("--out", default="figures")
    p.add_argument("--window", type=int, default=2000, help="moving-average window for the best-arm rate")
    p.add_argument("--width", type=float, default=7.0)
    p.add_argument("--height", type=float, default=3.0)
    a = p.parse_args()

    T = a.steps
    data = {}
    for key, *_ in SERIES:
        runs = load(a.results, key, T, a.drift_every, a.dwell)
        if runs:
            data[key] = (len(runs),) + curves(runs, T, a.window)
    if not data:
        raise SystemExit(f"No game logs in {a.results}/ for T={T}, e={a.drift_every}, dwell={a.dwell}. Run run_game.py first.")
    print(", ".join(f"{k}: {v[0]} run(s)" for k, v in data.items()))
    cps = np.nonzero(np.diff(next(iter(load(a.results, next(iter(data)), T, a.drift_every, a.dwell)))["regimes"]))[0] + 1

    fig, axes = plt.subplots(1, 2, figsize=(a.width, a.height), facecolor="white")
    for ax, which, ylabel in ((axes[0], "regret", "Cumulative pseudo-regret"),
                              (axes[1], "optimal", f"Best-arm rate ({fmt_count(a.window)}-step moving avg.)")):
        style_axes(ax)
        ax.set_facecolor("white")
        for key, label, color, ls, lw in SERIES:
            if key not in data:
                continue
            n, x_r, reg, x_o, opt = data[key]
            x, y = (x_r, reg) if which == "regret" else (x_o, opt)
            if n > 1:
                ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(x, y.mean(0), color=color, linestyle=ls, linewidth=lw, zorder=3, solid_capstyle="round")
        for c in cps:
            ax.axvline(c, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        if which == "regret":
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_count))
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, 1)
        ax.set_xlim(0, T)
        ax.set_xlabel("Time step", fontsize=8, color=INK2)
        ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    handles = [Line2D([0], [0], color=c, linestyle=ls, linewidth=lw, label=lab)
               for key, lab, c, ls, lw in SERIES if key in data]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK2,
               handlelength=2.4, columnspacing=1.1, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"game_regret.{ext}"), dpi=300, facecolor="white")
    print(f"saved {a.out}/game_regret.pdf / .png")


if __name__ == "__main__":
    main()
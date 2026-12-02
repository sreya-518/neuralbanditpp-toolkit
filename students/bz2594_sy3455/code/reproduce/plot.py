"""Figure 1: mean cumulative regret over the seeds, stationary stream (left) and non-stationary stream (right).
Sized for one column of the paper; it also prints the accuracies of the paper's Table 1 (whole stream and the last
100,000 rounds, which is what the original paper reports).

    python plot.py [results_dir] [output.png]
"""
import glob
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from run import DRIFT, EVERY, HERE, OPT

# Same ink and line widths as the ablation figures; NB2 dark and NB3 light, as in ablation/plot.py
INK, INK2, MUTED, LIGHT, GRID, AXIS, VIOLET = "#0b0b0b", "#52514e", "#898781", "#bdbcb4", "#e1e0d9", "#c3c2b7", "#6250d6"
STYLE = {
    "random": ("Random", dict(color=MUTED, ls=":", lw=1.1)),
    "linucb": ("LinUCB", dict(color=VIOLET, lw=1.1)),
    "nb2": ("NB2", dict(color=INK2, lw=1.1)),
    "nb3": ("NB3", dict(color=LIGHT, lw=1.4)),
}
STREAMS = {"stat": "Stationary", "nonstat": "Non-stationary"}
LAST = 100_000

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
})
millions = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M")

results = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "figure1.png")

curves = {}
for stream in STREAMS:
    for name in STYLE:
        files = sorted(glob.glob(os.path.join(results, f"{name}_{stream}_seed*.npy")))
        if files:
            curves[name, stream] = np.stack([np.load(f) for f in files])

fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.75), sharey=True)
for ax, stream in zip(axes, STREAMS):
    T = 0
    for name, (label, style) in STYLE.items():
        if (name, stream) in curves:
            curve = curves[name, stream].mean(0)
            T = (len(curve) - 1) * EVERY
            ax.plot(np.arange(len(curve)) * EVERY, curve, label=label, **style)
    if stream == "nonstat":
        for t in range(DRIFT, T, DRIFT):  # label shifts
            ax.axvline(t, color=AXIS, lw=0.6, ls=":", zorder=0)
    ax.set_title(STREAMS[stream], color=INK)
    ax.set_xlabel("Round", color=INK2)
    ax.set_xlim(0, T)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(millions)
    ax.yaxis.set_major_formatter(millions)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, length=2.5, width=0.6, color=AXIS)
axes[0].set_ylabel("Cumulative regret", color=INK2)
axes[0].legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)
fig.tight_layout(w_pad=0.6)
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", out)

print(f"\nAccuracy (%), mean ± sd over seeds: whole stream | last {LAST:,} rounds")
for (name, stream), c in curves.items():
    T = (c.shape[1] - 1) * EVERY
    full = OPT - c[:, -1] / T
    last = OPT - (c[:, -1] - c[:, -1 - LAST // EVERY]) / LAST
    print(f"  {STREAMS[stream]:15s} {STYLE[name][0]:7s} {100 * full.mean():6.2f} ± {100 * full.std(ddof=1):.2f} | "
          f"{100 * last.mean():6.2f} ± {100 * last.std(ddof=1):.2f}")

"""Shared plotting style for the paper's figures (matplotlib, vector PDF output)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[2] / "figures"

# Categorical palette, used in this fixed slot order (never cycled).  The order passes
# the colour-vision-deficiency and normal-vision separation checks for adjacent
# series on a white surface; four slots are below 3:1 contrast, so every figure
# also uses line styles and direct labels, and every number is repeated in a table.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"  # text and axes
MUTED = "#666666"  # secondary text, reference lines

# Colour follows the method, in every figure.
METHOD_COLOR = {
    "ours": SLOTS[0],
    "nb2": SLOTS[1],
    "nb3": SLOTS[2],
    "linucb": SLOTS[3],
    "lints": SLOTS[4],
    "banditron": SLOTS[5],
    "neuralucb": SLOTS[6],
    "bootstrap": SLOTS[7],
    "reference": MUTED,
}

COLUMN_WIDTH = 3.33  # inches, one column of ACM sigconf
TEXT_WIDTH = 7.0  # inches, both columns


def set_style():
    plt.rcParams.update({
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.linewidth": 0.5,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def mean_band(ax, x, ys, label=None, color=None, ls="-", lw=1.1, band=True, zorder=2):
    """Plot the across-seed mean of ``ys`` (n_seeds, L) with a +-1 standard error band."""
    ys = np.atleast_2d(ys)
    m = ys.mean(axis=0)
    line, = ax.plot(x, m, label=label, color=color, ls=ls, lw=lw, zorder=zorder)
    if band and ys.shape[0] > 1:
        se = ys.std(axis=0, ddof=1) / np.sqrt(ys.shape[0])
        ax.fill_between(x, m - se, m + se, color=line.get_color(), alpha=0.18, lw=0, zorder=zorder - 1)
    return line


def millions(ax, axis="x"):
    """Format an axis in millions of rounds."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v / 1e6:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def thousands(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v / 1e3:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def save(fig, name: str, fig_dir: Path = FIG_DIR):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf")
    fig.savefig(fig_dir / f"{name}.png", dpi=200)
    plt.close(fig)

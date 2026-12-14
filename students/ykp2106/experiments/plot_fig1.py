"""Reproduce Figure 1 of Allesiardo et al. (arXiv:1409.8191): cumulative regret over time on
Forest Cover Type, stationary (left) and with drift every P steps (right).

Reads only results/ (via check_reproduction.load_curves). Regret is P3: 0.93·t − Σ rewards.
Each line is the mean over seeds; the shaded band is the 95% CI across seeds.

    python experiments/plot_fig1.py --config experiments/configs/reproduction.yaml [--smoke]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.check_reproduction import DRIFT, STAT, load_curves  # noqa: E402
from experiments.plot_style import AXIS, GRID, INK, METHOD_STYLE, MUTED, save  # noqa: E402
from src.metrics import OFFLINE_ACCURACY  # noqa: E402

# Legend order and labels follow the paper's Figure 1.
SERIES = ("random", "banditron", "linucb", "cts", "nb2", "nb3")
LABELS = {"random": "Random", "banditron": "Banditron", "linucb": "LinUCB", "cts": "CTS",
          "nb2": "NB2", "nb3": "NB3"}
# Colors and line styles come from plot_style.METHOD_STYLE (one entity -> one color across Figures 1-4).
# Line styles are a second channel so no series is identified by color alone (and it prints in B/W).
STYLE = {k: dict(color=METHOD_STYLE[k]["color"], ls=METHOD_STYLE[k]["ls"]) for k in SERIES}
N_POINTS = 450  # plotted points per curve (every 5,000 steps at T = 2.25M)


def regret_band(rewards: np.ndarray, n_points: int = N_POINTS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps, seed-mean regret and 95% CI half-width, sampled at n_points evenly spaced steps.

    rewards: (seeds, T) uint8. Regret at step t (1-indexed) = 0.93·t − Σ_{s≤t} r_s (REPRODUCTION P3).
    """
    seeds, T = rewards.shape
    idx = np.unique(np.linspace(0, T - 1, min(n_points, T)).astype(np.int64))
    steps = idx + 1
    reg = np.empty((seeds, len(idx)))
    for i in range(seeds):
        reg[i] = OFFLINE_ACCURACY * steps - np.cumsum(rewards[i], dtype=np.int64)[idx]
    mean = reg.mean(axis=0)
    if seeds < 2:
        return steps, mean, np.zeros_like(mean)
    half = stats.t.ppf(0.975, seeds - 1) * reg.std(axis=0, ddof=1) / np.sqrt(seeds)
    return steps, mean, half


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Nudge end-label y positions apart (in data units) so names don't overlap, keeping order."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    out = np.empty_like(placed)
    out[order] = placed
    return out.tolist()


def plot_fig1(curves: dict[tuple[str, str], np.ndarray], drift_period: int, out_base: Path) -> list[Path]:
    """Draw the two-panel figure and save it as out_base.png and out_base.pdf; returns the paths."""
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    titles = {STAT: "Stationary", DRIFT: f"Non-stationary (classes shift every {drift_period:,} steps)"}
    ymax, T_max = 0.0, 1
    for ax, env in zip(axes, (STAT, DRIFT)):
        ends: list[tuple[str, float]] = []
        for algo in SERIES:
            if (env, algo) not in curves:
                continue
            steps, mean, half = regret_band(curves[(env, algo)])
            st = STYLE[algo]
            ax.fill_between(steps, mean - half, mean + half, color=st["color"], alpha=0.18, lw=0)
            ax.plot(steps, mean, color=st["color"], ls=st["ls"], lw=1.6, label=LABELS[algo])
            ends.append((algo, float(mean[-1])))
            ymax, T_max = max(ymax, float((mean + half).max())), max(T_max, int(steps[-1]))
        if env == DRIFT:
            for k in range(1, T_max // drift_period + 1):
                if k * drift_period < T_max:
                    ax.axvline(k * drift_period, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.set_title(titles[env], fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Time step (millions)")
        ax.set_xlim(0, T_max * 1.16)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}"))
        ax.set_xticks([t for t in np.arange(0, T_max + 1, T_max / 4.5 if T_max < 1e6 else 5e5)])
        ax._fig1_ends = ends  # stash for label placement once the shared y-limit is known
    axes[0].set_ylabel("Cumulative regret (millions)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}"))
    axes[0].set_ylim(0, ymax * 1.05)
    for ax in axes:
        ends = ax._fig1_ends
        ys = _spread_labels([y for _, y in ends], min_gap=ymax * 0.055)
        for (algo, _), y in zip(ends, ys):
            ax.annotate(LABELS[algo], xy=(T_max * 1.01, y), fontsize=7.5, color=INK, va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02), handlelength=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, out_base)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="output path without extension")
    args = ap.parse_args(argv)
    smoke = args.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(args.config.read_text())
    results_dir = Path(cfg["smoke"]["results_dir"]) if smoke else Path("results")
    drift_period = cfg["smoke"]["drift_period"] if smoke else cfg["drift_period"]
    curves, _, missing, _ = load_curves(results_dir, cfg, smoke)
    out = args.out or (results_dir / "fig1_reproduction" if smoke else Path("figures/fig1_reproduction"))
    for p in plot_fig1(curves, drift_period, out):
        print(f"wrote {p}")
    if missing:
        print(f"note: {len(missing)} run(s) missing; curves use the seeds found")


if __name__ == "__main__":
    main()

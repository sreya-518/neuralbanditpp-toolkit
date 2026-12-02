"""
plots.py
Figures for the report, built from the run logs in results/ written by run.py.

  figures/cumulative_regret.{pdf,png}   cumulative regret vs the offline comparator (paper Fig. 1 style)
  figures/accuracy.{pdf,png}            moving-average accuracy over time

Left panel = stationary stream, right panel = drifting stream (dotted lines mark the drift points).
Lines are the mean over runs, shaded bands are +-1 std. A panel is skipped if no results exist for it.
The numbers behind the figures are printed by:  python run.py --summary_only --algo all --steps ...

Recurring drift (--shifts), extension vs NeuralBandit2:
  figures/recur_overview.{pdf,png}     cumulative regret + moving-average accuracy over the whole run
  figures/recur_adaptation.{pdf,png}   accuracy around a change, aligned at the change point, for NEW vs REVISITED
                                       mappings (this is where memory shows up)

Usage
  python plots.py --steps 2250000 --drift_every 500000
  python plots.py --steps 100000 --drift_every 0          # only a stationary panel
"""
import argparse
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from evaluation.analysis import change_points, is_revisit, mode_name

# One colour per algorithm, the same in every figure (categorical slots 1-6 in fixed order; validated).
# Baselines are dashed as a second encoding (three of the colours are below 3:1 contrast on white).
SERIES = [  # (key, label, colour, linestyle, linewidth)
    ("nb1", "NeuralBandit1", "#2a78d6", "-", 1.9),
    ("nb2", "NeuralBandit2", "#eb6834", "-", 1.9),
    ("nb3", "NeuralBandit3", "#1baf7a", "-", 1.9),
    ("banditron", "Banditron", "#eda100", (0, (5, 2)), 1.6),
    ("linucb", "LinUCB", "#e87ba4", (0, (5, 2)), 1.6),
    ("cts", "CTS", "#008300", (0, (5, 2)), 1.6),
    ("random", "Random", "#898781", (0, (1, 2)), 1.3),
]

# Extension agents (NB2 keeps its orange). Orange / violet / teal pass the palette validator; the oracle agents are
# reference lines (ink = ceiling, gray = oracle reset), so they are dashed and labelled as such.
EXT_SERIES = [
    ("nb2", "NeuralBandit2", "#eb6834", "-", 1.9),
    ("nb2_reset", "NB2 + reset on alarm", "#0e9aa7", "-", 1.9),
    ("nb2_cpm", "NB2 + memory (ours)", "#7a4fc9", "-", 2.2),
    ("nb2_oracle_reset", "NB2 + oracle reset", "#898781", (0, (5, 2)), 1.5),
    ("nb2_oracle_cpm", "NB2 + oracle memory (ceiling)", "#0b0b0b", (0, (5, 2)), 1.5),
]

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def fmt_count(v, _pos=None):
    """1500000 -> '1.5M', 250000 -> '250k', 0 -> '0'."""
    if v == 0:
        return "0"
    if abs(v) >= 1e6:
        return f"{v / 1e6:g}M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def load_runs(out_dir, algo, T, drift_every, shifts=None):
    mode = mode_name(drift_every, shifts)                # must match run.py's result_path
    files = sorted(glob.glob(os.path.join(out_dir, f"{algo}_{mode}_T{T}_run*.npz")))
    return [np.load(f) for f in files]


def summarize_runs(runs, T, window):
    """Per-run cumulative regret and moving-average accuracy, sampled on a coarse grid (~600 points)."""
    stride = max(1, T // 600)
    pts = np.arange(stride, T + 1, stride)                   # step counts at which we sample
    reg, acc, comp_acc = [], [], []
    for d in runs:
        r = d["reward"].astype(np.int64)
        c = d["comp"].astype(np.int64)
        assert len(r) == T, f"run has {len(r)} steps, expected {T}"
        cum_reg = np.cumsum(c - r)
        cum_r = np.concatenate([[0], np.cumsum(r)])
        reg.append(np.concatenate([[0], cum_reg[pts - 1]]))
        ma = (cum_r[pts] - cum_r[np.maximum(pts - window, 0)]) / window
        acc.append(np.where(pts >= window, ma, np.nan))
        comp_acc.append(c.mean())
    reg, acc = np.array(reg), np.array(acc)
    return {
        "x_reg": np.concatenate([[0], pts]), "reg_mean": reg.mean(0), "reg_std": reg.std(0),
        "x_acc": pts, "acc_mean": acc.mean(0), "acc_std": acc.std(0),
        "comp_acc": float(np.mean(comp_acc)), "n": len(runs),
    }


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7, length=2.5, width=0.7, color=AXIS)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))


def mark_drifts(ax, T, drift_every):
    k = 1
    while drift_every and k * drift_every < T:
        ax.axvline(k * drift_every, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        k += 1
    if drift_every and drift_every < T:
        ax.text(drift_every, 1.0, " drift", transform=ax.get_xaxis_transform(), va="bottom",
                ha="left", fontsize=6.5, color=INK2)


def make_figure(panels, algos_present, kind, T, drift_every, ylabel, out_base, width, height, window):
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), sharey=True, squeeze=False,
                             facecolor="white")
    for ax, (mode, data) in zip(axes[0], panels):
        style_axes(ax)
        ax.set_facecolor("white")
        title = "Stationary" if mode == "stationary" else f"Non-stationary (class swap every {fmt_count(drift_every)})"
        ax.set_title(title, loc="left", fontsize=8, color=INK, pad=10)
        for key, label, color, ls, lw in SERIES:
            if key not in data:
                continue
            s = data[key]
            x, m, sd = (s["x_reg"], s["reg_mean"], s["reg_std"]) if kind == "regret" else \
                       (s["x_acc"], s["acc_mean"], s["acc_std"])
            if s["n"] > 1:
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(x, m, color=color, linestyle=ls, linewidth=lw, zorder=3,
                    solid_capstyle="round")
        if mode == "drift":
            mark_drifts(ax, T, drift_every)
        if kind == "accuracy":
            comp = np.mean([data[k]["comp_acc"] for k in data])
            ax.axhline(comp, color=INK2, linewidth=0.8, zorder=2)
            if ax is axes[0][0]:                       # label once; the right panel shares the y-axis
                ax.text(T * 0.015, comp + 0.012, "offline comparator", ha="left", va="bottom",
                        fontsize=6.5, color=INK2)
            ax.set_ylim(0, 1)
        ax.set_xlim(0, T)
        ax.set_xlabel("Time step", fontsize=8, color=INK2)
    axes[0][0].set_ylabel(ylabel, fontsize=8, color=INK2)
    if kind == "regret":
        axes[0][0].yaxis.set_major_formatter(FuncFormatter(fmt_count))
        axes[0][0].set_ylim(bottom=min(0, axes[0][0].get_ylim()[0]))
    handles = [Line2D([0], [0], color=c, linestyle=ls, linewidth=lw, label=lab)
               for key, lab, c, ls, lw in SERIES if key in algos_present]
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), frameon=False,
               fontsize=7.5, labelcolor=INK2, handlelength=2.4, columnspacing=1.1,
               bbox_to_anchor=(0.5, 0.0))
    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"saved {out_base}.pdf / .png")

# ---------------------------------------------------------------- recurring drift
def save(fig, out_base):
    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"saved {out_base}.pdf / .png")


def legend_below(fig, keys, ncol):
    handles = [Line2D([0], [0], color=c, linestyle=ls, linewidth=lw, label=lab)
               for key, lab, c, ls, lw in EXT_SERIES if key in keys]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=7.5, labelcolor=INK2,
               handlelength=2.4, columnspacing=1.1, bbox_to_anchor=(0.5, 0.0))


def recur_overview(data, T, every, shifts, window, out_base, width, height):
    """Cumulative regret (left) and moving-average accuracy (right); dotted lines = changes, labels = mapping."""
    fig, axes = plt.subplots(1, 2, figsize=(width, height), facecolor="white")
    for ax, kind, ylabel in ((axes[0], "regret", "Cumulative regret"),
                             (axes[1], "accuracy", f"Accuracy ({fmt_count(window)}-step moving avg.)")):
        style_axes(ax)
        ax.set_facecolor("white")
        for key, label, color, ls, lw in EXT_SERIES:
            if key not in data:
                continue
            s = data[key]
            x, m, sd = (s["x_reg"], s["reg_mean"], s["reg_std"]) if kind == "regret" else \
                       (s["x_acc"], s["acc_mean"], s["acc_std"])
            if s["n"] > 1:
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(x, m, color=color, linestyle=ls, linewidth=lw, zorder=3, solid_capstyle="round")
        for c in change_points(T, every, shifts):
            ax.axvline(c, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        for k in range(0, T // every + 1):                     # mapping label above each regime
            ax.text(min(k * every + every / 2, T), 1.0, f"m{shifts[k % len(shifts)]}", transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", fontsize=6.5, color=INK2)
        if kind == "accuracy":
            comp = np.mean([data[k]["comp_acc"] for k in data])
            ax.axhline(comp, color=INK2, linewidth=0.8, zorder=2)
            ax.text(T * 0.015, comp + 0.012, "offline comparator", ha="left", va="bottom", fontsize=6.5, color=INK2)
            ax.set_ylim(0, 1)
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_count))
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.set_xlim(0, T)
        ax.set_xlabel("Time step", fontsize=8, color=INK2)
        ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    fig.suptitle(f"Recurring drift: mappings {', '.join('m' + str(s) for s in shifts)} repeat, changing every {fmt_count(every)}",
                 x=0.01, ha="left", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    legend_below(fig, data, 3)
    save(fig, out_base)


def aligned_curves(files, cps, is_rev, T, pre, post, smooth):
    """Per run: mean accuracy curve over its new / revisited changes, from `pre` steps before to `post` after."""
    out = {False: [], True: []}
    for f in files:
        r = np.load(f)["reward"].astype(np.float64)
        cs = np.concatenate([[0], np.cumsum(r)])
        acc = {False: [], True: []}
        for c in cps:
            if c + post > T or c - pre < smooth:
                continue
            t = np.arange(c - pre, c + post + 1)
            acc[is_rev(c)].append((cs[t] - cs[t - smooth]) / smooth)       # trailing moving average ending at t
        for rev in (False, True):
            if acc[rev]:
                out[rev].append(np.mean(acc[rev], axis=0))
    return out


def recur_adaptation(results, algos, T, every, shifts, out_base, width, height, pre=2000, post=40000, smooth=500):
    cps = change_points(T, every, shifts)
    rev = lambda c: is_revisit(c, every, shifts)
    x = np.arange(-pre, post + 1)
    fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True, facecolor="white")
    present = set()
    for key, label, color, ls, lw in EXT_SERIES:
        if key not in algos:
            continue
        files = sorted(glob.glob(os.path.join(results, f"{key}_{mode_name(every, shifts)}_T{T}_run*.npz")))
        if not files:
            continue
        present.add(key)
        curves = aligned_curves(files, cps, rev, T, pre, post, smooth)
        for ax, is_r in zip(axes, (False, True)):
            if not curves[is_r]:
                continue
            A = np.array(curves[is_r])
            if len(A) > 1:
                ax.fill_between(x, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(x, A.mean(0), color=color, linestyle=ls, linewidth=lw, zorder=3, solid_capstyle="round")
    for ax, title in zip(axes, ("New mapping", "Revisited mapping")):
        style_axes(ax)
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=8, color=INK, pad=10)
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        ax.set_xlim(-pre, post)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Steps since the change", fontsize=8, color=INK2)
    axes[0].set_ylabel(f"Accuracy ({smooth}-step moving avg.)", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    legend_below(fig, present, 3)
    save(fig, out_base)


def main_recurring(a, shifts):
    T, every = a.steps, a.drift_every
    window = a.window or min(10_000, max(100, T // 20))
    algos = a.algos.split(",")
    data = {}
    for key, *_ in EXT_SERIES:
        if key in algos:
            runs = load_runs(a.results, key, T, every, shifts)
            if runs:
                data[key] = summarize_runs(runs, T, window)
    if not data:
        raise SystemExit(f"No logs for {algos} ({mode_name(every, shifts)}, T={T}) in {a.results}/")
    print(", ".join(f"{k}:{v['n']} run(s)" for k, v in data.items()))
    recur_overview(data, T, every, shifts, window, os.path.join(a.out, "recur_overview"), a.width, a.height)
    recur_adaptation(a.results, algos, T, every, shifts, os.path.join(a.out, "recur_adaptation"),
                     a.width, a.height, post=a.zoom)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_250_000, help="T used when the runs were made")
    p.add_argument("--drift_every", type=int, default=500_000, help="drift period of the drift runs (0 = none)")
    p.add_argument("--window", type=int, default=0, help="moving-average window for accuracy (0 = auto)")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--width", type=float, default=7.0, help="inches; 7.0 fits a two-column ACM figure*")
    p.add_argument("--height", type=float, default=3.0)
    p.add_argument("--shifts", default="", help="recurring drift (e.g. 0,1,2): draw the extension figures instead")
    p.add_argument("--algos", default="nb2,nb2_reset,nb2_cpm,nb2_oracle_reset,nb2_oracle_cpm",
                   help="agents in the recurring-drift figures")
    p.add_argument("--zoom", type=int, default=40_000, help="steps after a change shown in the adaptation figure")
    a = p.parse_args()
    if a.shifts:
        main_recurring(a, [int(x) for x in a.shifts.split(",")])
        return

    T = a.steps
    window = a.window or min(10_000, max(100, T // 20))
    panels, algos_present = [], set()
    for mode, de in (("stationary", 0), ("drift", a.drift_every)):
        if mode == "drift" and not de:
            continue
        data = {}
        for key, *_ in SERIES:
            runs = load_runs(a.results, key, T, de)
            if runs:
                data[key] = summarize_runs(runs, T, window)
        if data:
            panels.append((mode, data))
            algos_present |= set(data)
            print(f"[{mode}] " + ", ".join(f"{k}:{v['n']} run(s)" for k, v in data.items()))
    if not panels:
        raise SystemExit(f"No results found in {a.results}/ for T={T}. Run run.py first (same --steps).")

    make_figure(panels, algos_present, "regret", T, a.drift_every, "Cumulative regret",
                os.path.join(a.out, "cumulative_regret"), a.width, a.height, window)
    make_figure(panels, algos_present, "accuracy", T, a.drift_every,
                f"Accuracy ({fmt_count(window)}-step moving avg.)",
                os.path.join(a.out, "accuracy"), a.width, a.height, window)


if __name__ == "__main__":
    main()
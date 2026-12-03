"""Build the two paper figures from the saved runs of neuralbandit_extended.py.

Usage (in the folder that contains results_extension_full/):
    python3 make_paper_figures.py
Writes fig_reproduction.pdf and fig_extension.pdf; upload both to figures/ in Overleaf.
"""
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIRS = [os.path.join(HERE, "results_extension_full"), os.path.join(HERE, "results_full")]
SEEDS = [0, 1, 2]
DRIFT, WINDOW, ORACLE = 500_000, 10_000, 0.93

REPRO = ["Banditron", "LinUCB", "CTS", "NB2", "NB3", "NB2-capped"]
EXT = ["NB2-capped", "DA-NB-explore", "DA-NB-reset", "DA-NB", "DA-NB-oracle"]
COLORS = {"Banditron": "#2a78d6", "LinUCB": "#eb6834", "CTS": "#1baf7a", "NB2": "#eda100",
          "NB3": "#e87ba4", "NB2-capped": "#008300",
          "DA-NB-explore": "#eda100", "DA-NB-reset": "#2a78d6", "DA-NB": "#e34948", "DA-NB-oracle": "#6250d6"}
LABELS = {"NB2": "NB2 (uncapped)", "DA-NB-explore": "adaptive $\\gamma$ only", "DA-NB-reset": "EXP3 reset only",
          "DA-NB": "DA-NB (both)", "DA-NB-oracle": "DA-NB, oracle alarms"}
matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def load(alg, env, seed):
    """Most recent saved run for (algorithm, environment, seed)."""
    tag = f"{alg}_{env}_seed{seed}.npz"
    files = []
    for d in RESULT_DIRS:
        files += [f for f in glob.glob(os.path.join(d, "*" + tag))
                  if os.path.basename(f) in (tag,) or os.path.basename(f).endswith("_" + tag)]
    if not files:
        raise FileNotFoundError(f"no saved run for {tag} in {RESULT_DIRS}")
    with np.load(max(files, key=os.path.getmtime)) as d:
        return {"rewards": d["rewards"], "gamma": d["gamma"] if "gamma" in d.files else None}


def rolling(r, w=WINDOW):
    c = np.cumsum(np.insert(r.astype(float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


def style(ax):
    ax.grid(True, color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)


# ---- Figure 1: reproduction (accuracy + regret, stationary + drift) ----
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
for row, env in enumerate(["stat", "nonstat"]):
    ax_a, ax_r = axes[row]
    for alg in REPRO:
        runs = [load(alg, env, s)["rewards"] for s in SEEDS]
        acc = np.stack([rolling(r) for r in runs])
        reg = np.stack([ORACLE * np.arange(1, len(r) + 1) - np.cumsum(r, dtype=np.int64) for r in runs])
        for ax, v, t0 in ((ax_a, acc, WINDOW), (ax_r, reg / 1e3, 1)):
            t = np.arange(v.shape[1]) + t0
            k = max(1, len(t) // 1500)
            mu, sd = v.mean(0)[::k], v.std(0)[::k]
            ax.plot(t[::k] / 1e6, mu, color=COLORS[alg], lw=1.1, label=LABELS.get(alg, alg))
            ax.fill_between(t[::k] / 1e6, mu - sd, mu + sd, color=COLORS[alg], alpha=0.15, lw=0)
    ax_a.set_ylim(0, 1)
    ax_a.set_ylabel("Accuracy (10k window)")
    ax_r.set_ylabel("Regret ($\\times 10^3$)")
    title = "Stationary" if env == "stat" else "Non-stationary"
    for ax in (ax_a, ax_r):
        style(ax)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Iteration ($\\times 10^6$)")
        if env == "nonstat":
            for d in (0.5, 1.0):
                ax.axvline(d, color="#52514e", lw=0.7, ls=(0, (3, 3)))
    ax_a.axhline(0.4876, color="#8a8984", lw=0.7, ls=":")
axes[0, 0].legend(ncol=3, fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_reproduction.pdf"))
plt.close(fig)

# ---- Figure 2: extension around each drift (accuracy and gamma_t) ----
fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex="col",
                         gridspec_kw={"height_ratios": [2.2, 1]})
windows = [(480_000, 720_000), (980_000, 1_220_000)]
data = {alg: [load(alg, "nonstat", s) for s in SEEDS] for alg in EXT}
for col, (lo, hi) in enumerate(windows):
    for alg in EXT:
        acc = np.mean([rolling(r["rewards"]) for r in data[alg]], axis=0)
        t = np.arange(len(acc)) + WINDOW
        m = (t >= lo) & (t <= hi)
        axes[0, col].plot(t[m] / 1e3, acc[m], color=COLORS[alg], lw=1.1, label=LABELS.get(alg, alg),
                          ls="--" if alg == "DA-NB-oracle" else "-")
        g = data[alg][0]["gamma"]
        if g is not None and np.isfinite(g).any():
            g = np.nanmean([r["gamma"] for r in data[alg]], axis=0)
            tg = np.arange(len(g))
            m = (tg >= lo) & (tg <= hi)
            axes[1, col].plot(tg[m][::50] / 1e3, g[m][::50], color=COLORS[alg], lw=1.0,
                              ls="--" if alg == "DA-NB-oracle" else "-")
    d = DRIFT * (col + 1)
    for ax in axes[:, col]:
        style(ax)
        ax.axvline(d / 1e3, color="#52514e", lw=0.7, ls=(0, (3, 3)))
    axes[0, col].set_title(f"Drift {col + 1} (iteration {d // 1000}k)", fontsize=8)
    axes[1, col].set_xlabel("Iteration ($\\times 10^3$)")
axes[0, 0].set_ylabel("Accuracy (10k window)")
axes[1, 0].set_ylabel("$\\gamma_t$")
axes[0, 1].legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_extension.pdf"))
plt.close(fig)
print("wrote fig_reproduction.pdf and fig_extension.pdf")

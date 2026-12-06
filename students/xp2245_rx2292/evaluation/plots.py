"""Figures: regret and accuracy curves, and the step-size / saturation figure (Figure 4)."""
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics import MAJORITY_ACCURACY, ORACLE_ACCURACY, moving_average


def plot_curves(runs_by_method, ax, kind="regret", drift_interval=None, title=""):
    """Mean over seeds of cumulative regret (kind='regret') or 10k moving accuracy (kind='accuracy').
    runs_by_method: {display name: list of reward arrays (one per seed)}."""
    step = 1000                                      # plot every 1000th round (curves are smooth)
    for name, curves in runs_by_method.items():
        if not curves:
            continue
        n = len(curves[0])
        if kind == "regret":
            y = np.mean([np.cumsum(ORACLE_ACCURACY - c) for c in curves], axis=0)
        else:
            y = np.mean([moving_average(c) for c in curves], axis=0)
        ax.plot(np.arange(1, n + 1)[::step], y[::step], label=name, lw=1.4)
    if drift_interval:
        for t in range(drift_interval, n, drift_interval):
            ax.axvline(t, color="gray", ls=":", lw=1)
    if kind == "accuracy":
        ax.axhline(MAJORITY_ACCURACY, color="black", ls="--", lw=0.8)
        ax.text(n * 0.01, MAJORITY_ACCURACY + 0.005, "always majority class (48.8%)", fontsize=7)
    ax.set(title=title, xlabel="Round",
           ylabel="Cumulative regret vs 93% reference" if kind == "regret" else "Accuracy (10k moving average)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left" if kind == "regret" else "lower right", fontsize=8)


def plot_step_sizes(records, labels):
    """Figure 4. records: {key: output of evaluation.runs.record_step_sizes}; labels: {key: name}.
    Left: mean weight-step size on normal vs exploration rounds. Right: share of committee networks
    whose gradient is exactly zero (saturated sigmoids, no longer learning) over time."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, (k, label) in enumerate(labels.items()):
        e, gn, sn = records[k]["explore"], records[k]["grad_norm"], records[k]["step_norm"].mean(axis=1)
        saturated = (gn < 1e-12) & ~e[:, None]
        axes[0].bar(np.arange(2) + i * 0.27, [sn[~e].mean(), sn[e].mean()], width=0.27, label=label)
        axes[1].plot(np.arange(len(e))[::200], moving_average(saturated.mean(axis=1), 2_000)[::200], label=label)
    axes[0].set(xticks=np.arange(2) + 0.27, xticklabels=["normal rounds", "exploration rounds"], yscale="log",
                ylabel="mean weight-step size (L2 norm)", title="Size of the weight update")
    axes[1].set(xlabel="Round", ylabel="share of committee networks with zero gradient",
                title="Saturated (no longer learning) networks", ylim=(-0.02, 1))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def step_size_table(records, labels):
    """Table 6b numbers for each optimizer."""
    import pandas as pd
    rows = []
    for k, label in labels.items():
        e, gn_m, sn_m = records[k]["explore"], records[k]["grad_norm"], records[k]["step_norm"]
        gn, sn = gn_m.mean(axis=1), sn_m.mean(axis=1)
        saturated = (gn_m < 1e-12) & ~e[:, None]
        rows.append({"optimizer": label, "exploration rounds": f"{e.mean():.2%}",
                     "gradient norm, exploration / normal": f"{gn[e].mean() / gn[~e].mean():,.0f}×",
                     "weight step, exploration / normal": f"{sn[e].mean() / sn[~e].mean():,.0f}×",
                     "share of all weight movement from exploration rounds": f"{sn[e].sum() / sn.sum():.0%}",
                     "saturated networks (last 50k rounds)":
                         f"{saturated[-50_000:].sum() / (~e[-50_000:]).sum() / gn_m.shape[1]:.0%}"})
    return pd.DataFrame(rows).set_index("optimizer")

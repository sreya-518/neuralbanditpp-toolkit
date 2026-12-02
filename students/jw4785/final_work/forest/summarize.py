"""Aggregate prequential Forest scores and draw stationary and drift learning curves."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def summarize(out):
    curves = pd.read_csv(out / "curves.csv")
    keys = ["algorithm", "seed", "stream"]
    curves["accuracy"] = curves.hits / curves.rows
    curves["cum_accuracy"] = curves.groupby(keys).hits.cumsum() / curves.end_round
    if not curves.groupby(keys).rows.sum().eq(1_500_000).all() or curves.groupby(keys).ngroups != 24:
        raise ValueError("Incomplete run")
    early = curves[curves.end_round <= 500_000].pivot(index=["algorithm", "seed", "end_round"], columns="stream", values="hits")
    if not (early.stationary == early.cyclic).all():
        raise ValueError("Stationary and cyclic replays diverged before the first label shift.")

    seed_rows = []
    for key, subset in curves.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        for metric, first, last in [
            ("overall", 0, 1_500_000), ("last_100k", 1_400_000, 1_500_000),
            ("pre_shift1", 475_000, 500_000), ("post_shift1", 500_000, 525_000),
            ("pre_shift2", 975_000, 1_000_000), ("post_shift2", 1_000_000, 1_025_000),
            ("last_25k", 1_475_000, 1_500_000)
        ]:
            window = subset[subset.end_round.between(first, last, inclusive="right")]
            row[metric] = window.hits.sum() / window.rows.sum()
        seed_rows.append(row)
    by_seed = pd.DataFrame(seed_rows)
    by_seed.to_csv(out / "by_seed.csv", index=False)
    summary = by_seed.drop(columns="seed").groupby(["algorithm", "stream"], sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), sharey=True, constrained_layout=True)
    colors = {"NB1":"#526D9A", "NB2":"#0B7568", "NB3":"#C46224", "Banditron":"#64516A"}
    for ax, (stream, title) in zip(axes, [("stationary", "Stationary classes"), ("cyclic", "Cyclic class remapping")]):
        subset = curves.loc[curves.stream == stream]
        for method, color in colors.items():
            group = subset[subset.algorithm == method].groupby("end_round").accuracy
            y = group.mean()
            x = y.index / 1e6
            ax.plot(x, y, label=method, color=color, linewidth=1.7)
        if stream == "cyclic":
            for location in (0.5, 1.0):
                ax.axvline(location, color="#677078", linewidth=0.9, linestyle="--", zorder=0)
        ax.axhline(1/7, color="#82878B", linewidth=0.8, ls=":", label="Uniform random")
        ax.set(title=title, xlabel="Online interactions (millions)", xlim=(0, 1.5), ylim=(0, .90), xticks=[0,.5,1,1.5])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Accuracy in each 25,000-round block")
    axes[0].legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    figure.savefig(out / "forest_learning.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent / "results")

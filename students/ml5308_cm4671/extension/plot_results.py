"""Save accuracy figures from an existing run.py results folder."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def save(fig, folder, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    with (folder / "runs.csv").open(newline="") as source:
        runs = list(csv.DictReader(source))
    if not runs:
        parser.error("runs.csv contains no completed runs.")

    methods = list(dict.fromkeys(run["method"] for run in runs))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    fig_bar, bars = plt.subplots(figsize=(8, 3.8), layout="constrained")

    interval = int(runs[0].get("drift_interval", 0))
    if interval > 0:
        fig_drift, drift_ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        horizon = int(runs[0]["rounds"])
        for switch in range(interval + 1, horizon + 1, interval):
            drift_ax.axvline(switch, color="0.55", linestyle="--", linewidth=0.8)
        drift_ax.set(xlabel="Round", ylabel="Rolling reward rate", ylim=(0, 1))
        drift_ax.yaxis.set_major_formatter(PercentFormatter(1))

    for i, method in enumerate(methods):
        curves = []
        rolling = []
        for run in runs:
            if run["method"] != method:
                continue
            log = folder / f"{method}_{run['seed']}.csv"
            data = np.loadtxt(log, delimiter=",", skiprows=1, usecols=(0, 4), ndmin=2)
            rounds, total = data.T
            if not np.array_equal(rounds, np.arange(1, int(run["rounds"]) + 1)):
                raise ValueError(f"Incomplete or invalid round log: {log}")
            curves.append(total / rounds)
            if interval > 0:
                # Keep windows short enough to show recovery in the pilot.
                width = min(10000, max(1, interval // 10), len(rounds))
                cumulative = np.r_[0., total]
                rolling.append((cumulative[width:] - cumulative[:-width]) / width)

        curves = np.stack(curves)
        mean = curves.mean(axis=0)
        low, high = curves.min(axis=0), curves.max(axis=0)
        line, = ax.plot(rounds, mean, label=method)
        if len(curves) > 1:
            ax.fill_between(rounds, low, high, color=line.get_color(), alpha=0.15)
        if interval > 0:
            drift_ax.plot(rounds[width - 1:], np.mean(rolling, axis=0),
                          color=line.get_color(), label=method)
        bars.barh(i, mean[-1], color=line.get_color(),
                  xerr=[[max(0., mean[-1] - low[-1])], [max(0., high[-1] - mean[-1])]], capsize=3)
        bars.text(min(0.98, high[-1] + 0.018), i, f"{mean[-1]:.1%}", va="center",
                  ha="right" if high[-1] > 0.92 else "left")

    ax.set(xlabel="Round", ylabel="Cumulative reward rate" if interval else "Cumulative accuracy", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="best")
    bars.set(xlabel="Overall reward rate" if interval else "Overall accuracy", xlim=(0, 1), yticks=range(len(methods)),
             yticklabels=methods)
    bars.xaxis.set_major_formatter(PercentFormatter(1))
    bars.invert_yaxis()
    save(fig, folder, "cumulative_accuracy")
    save(fig_bar, folder, "overall_accuracy")
    if interval > 0:
        drift_ax.legend(loc="best")
        save(fig_drift, folder, "rolling_reward")
    print(f"Saved cumulative_accuracy and overall_accuracy (PNG and PDF) in {folder}")


if __name__ == "__main__":
    main()

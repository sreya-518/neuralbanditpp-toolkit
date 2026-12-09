"""Draw the paper's figures from the window logs (run after study/run.py)."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import load  # noqa: E402

OUT = HERE.parent / "paper"
STYLE = {
    "Banditron": ("#8a8f98", ":"), "LinUCB": ("#b07d2b", "-."),
    "NB2-literal": ("#9db7e0", "--"), "NB3-literal": ("#9fd6d2", "--"),
    "NB2": ("#164595", "-"), "NB3": ("#008e89", "-"),
    "Tracking": ("#c8102e", "-"), "D-eps-greedy": ("#6b6f76", ":"),
}
LABEL = {"NB2-literal": "NB2 (literal)", "NB3-literal": "NB3 (literal)", "NB2": "NB2 (unweighted)",
         "NB3": "NB3 (unweighted)", "Tracking": "Tracking committee (ours)",
         "D-eps-greedy": r"Discounted $\epsilon$-greedy"}
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False})


def curves(protocol, runs, method, condition, group=1, column=1):
    series = [t[:, column] / t[:, 2] for (m, c, _), (_, t) in runs.items() if m == method and c == condition]
    mean = np.mean(series, axis=0)
    mean = mean[:len(mean) // group * group].reshape(-1, group).mean(axis=1)
    ends = protocol["window"] * group * np.arange(1, len(mean) + 1)
    return ends, mean


def forest():
    protocol, runs = load(HERE / "forest" / "protocol.json")
    methods = ["Banditron", "LinUCB", "NB2-literal", "NB3-literal", "NB2", "NB3", "Tracking"]
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), layout="constrained")
    for method in methods:
        color, style = STYLE[method]
        width = 1.5 if method == "Tracking" else 1.0
        ends, rate = curves(protocol, runs, method, "stationary")
        regret = np.cumsum((protocol["reference_accuracy"] - rate) * protocol["window"])
        axes[0].plot(ends / 1e6, regret / 1e3, color=color, ls=style, lw=width, label=LABEL.get(method, method))
        ends, rate = curves(protocol, runs, method, "cyclic", group=5)
        axes[1].plot(ends / 1e6, 100 * rate, color=color, ls=style, lw=width)
        ends, rate = curves(protocol, runs, method, "cyclic")
        keep = (ends > 0.45e6) & (ends <= 0.8e6)
        axes[2].plot(ends[keep] / 1e6, 100 * rate[keep], color=color, ls=style, lw=width)
    axes[0].set(xlabel="Round (millions)", ylabel="Cumulative regret (thousands)", title="(a) Stationary stream")
    axes[1].set(xlabel="Round (millions)", ylabel="Online accuracy (%)", title="(b) Cyclic label shifts", ylim=(0, 85))
    axes[2].set(xlabel="Round (millions)", title="(c) First shift, 5,000-round windows", ylim=(0, 85))
    for axis in axes[1:]:
        for shift in (0.5, 1.0):
            if axis.get_xlim()[0] < shift < axis.get_xlim()[1]:
                axis.axvline(shift, color="#444", lw=0.5, ls=":")
    for axis in axes:
        axis.title.set_fontsize(8)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=7,
                  handlelength=2.2, columnspacing=1.0, fontsize=6.6)
    figure.savefig(OUT / "forest_streams.pdf")


def routing():
    protocol, runs = load(HERE / "routing" / "protocol.json")
    figure, axis = plt.subplots(figsize=(3.35, 2.35), layout="constrained")
    for method in ["D-eps-greedy", "LinUCB", "NB2", "NB3", "Tracking"]:
        color, style = STYLE[method]
        ends, rate = curves(protocol, runs, method, "price", group=4)
        axis.plot(ends / 1e3, rate, color=color, ls=style, lw=1.5 if method == "Tracking" else 1.0,
                  label=LABEL.get(method, method))
    per = protocol["interval"]
    fixed = {m: curves(protocol, runs, m, "price", group=per // protocol["window"])[1]
             for m in protocol["methods"] if m.startswith("Fixed-")}
    best = np.max(list(fixed.values()), axis=0)
    for phase, level in enumerate(best):
        axis.hlines(level, phase * per / 1e3, (phase + 1) * per / 1e3, color="#222", lw=0.6, ls=(0, (1, 2)),
                    label="Best fixed model" if phase == 0 else None)
    for shift in range(per, protocol["rounds"], per):
        axis.axvline(shift / 1e3, color="#444", lw=0.5, ls=":")
    axis.set(xlabel="Round (thousands)", ylabel=r"Online utility ($\lambda=1$)", ylim=(0.78, 0.94))
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=6.0,
                  handlelength=2.0, columnspacing=0.8)
    figure.savefig(OUT / "routing_price.pdf")


def members():
    """Share of rounds on which the responsible member has each learning rate (cyclic Forest)."""
    protocol, runs = load(HERE / "forest" / "protocol.json")
    rates = protocol["committee"]["rates"]
    n_rates = len(rates)
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True, layout="constrained")
    for axis, method in zip(axes, ["NB2", "Tracking"]):
        tables = [t for (m, c, _), (h, t) in runs.items() if m == method and c == "cyclic"]
        first = [h for (m, c, _), (h, t) in runs.items() if m == method and c == "cyclic"][0].index("member0")
        usage = np.mean([t[:, first:] / t[:, [2]] for t in tables], axis=0)
        usage = usage[:len(usage) // 5 * 5].reshape(-1, 5, usage.shape[1]).mean(axis=1)
        ends = protocol["window"] * 5 * np.arange(1, len(usage) + 1) / 1e6
        for r, (rate, color) in enumerate(zip(rates, ["#164595", "#008e89", "#c8102e"])):
            axis.plot(ends, 100 * usage[:, r::n_rates].sum(axis=1), color=color, lw=1.1, label=rf"$\eta_m={rate:g}$")
        for shift in (0.5, 1.0):
            axis.axvline(shift, color="#444", lw=0.5, ls=":")
        axis.set(xlabel="Round (millions)", title=LABEL[method].replace(" (ours)", ""))
        axis.title.set_fontsize(7.5)
    axes[0].set_ylabel("Responsible member (%)")
    axes[0].legend(fontsize=6.2, handlelength=1.6)
    figure.savefig(OUT / "members.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    forest()
    routing()

"""Figures from results/ -> figures/*.pdf. Fixed PDF metadata makes reruns byte-identical."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nb import algos, metrics  # noqa: E402
from nb.run import RESULTS, collect, read_config, slug, tuning_jobs, tuning_label, view  # noqa: E402

FIGURES = ROOT / "figures"
COLORS = {"Random": "0.6", "Banditron": "tab:brown", "LinUCB": "tab:blue", "CTS": "tab:cyan",
          "NB2": "tab:green", "NB3-raw": "tab:red", "NB3-clip": "tab:purple",
          "NB3-clip+C1": "tab:orange", "NB3-clip+C1-alpha0": "tab:pink", "NB3-clip+EXP3-FS": "tab:olive",
          "NB3-raw+C1": "tab:gray"}
# Distinct linestyles for methods with similar colors; every figure uses the same style per method.
STYLES = {"Random": "-", "Banditron": ":", "LinUCB": "-", "CTS": "--",
          "NB2": "-", "NB3-raw": "-", "NB3-clip": "-", "NB3-clip+C1": "-",
          "NB3-clip+C1-alpha0": ":", "NB3-clip+EXP3-FS": "-.", "NB3-raw+C1": "--"}
ABLATION_CELLS = {"NB3-clip+C1-alpha0", "NB3-clip+EXP3-FS"}  # shown in the 2x2 outputs, not in main_accuracy
PAPER_METHODS = ["Random", "Banditron", "LinUCB", "CTS", "NB2", "NB3-raw"]  # the methods of the paper's Fig. 1
MAIN_METHODS = PAPER_METHODS + ["NB3-clip", "NB3-clip+C1"]
LAMBDAS = ["0.01", "0.1", "1"]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1})


def draw(ax, x, y, name, **kwargs):
    """Plot with this method's color and linestyle (shared across every figure)."""
    ax.plot(x, y, color=COLORS[name], linestyle=STYLES[name], **kwargs)


def save(fig, name, formats=("pdf",)):
    FIGURES.mkdir(exist_ok=True)
    for fmt in formats:
        path = FIGURES / f"{name}.{fmt}"
        if fmt == "pdf":
            fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
        else:
            fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"wrote figures/{name}.{fmt}")
    plt.close(fig)


def mark_drifts(ax, drift_every, T):
    for d in range(drift_every, T, drift_every):
        ax.axvline(d / 1000, color="k", linestyle=":", linewidth=0.8)


def legend_below(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, -0.04), frameon=False)


def smoke_accuracy():
    """Per-block accuracy of the smoke runs; drift5k only checks that feedback follows the drifts."""
    runs = collect("smoke")
    if not runs:
        return
    cfg = read_config("smoke")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for ax, (setting, drift_every) in zip(axes, cfg["settings"].items()):
        for name in COLORS:
            if (name, setting) not in runs:
                continue
            correct = runs[name, setting][cfg["seeds"][0]]["correct"]
            blocks = np.arange(1, len(correct) + 1)
            draw(ax, blocks, correct / 1000, name, label=name)
        if drift_every:
            mark_drifts(ax, drift_every, cfg["T"])
        ax.set_title(f"smoke, {setting}, seed {cfg['seeds'][0]}")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("accuracy per 1,000-round block")
    legend_below(fig, axes[0], ncol=len(COLORS))
    save(fig, "smoke_accuracy")


def drift_tuning(algo):
    """10k-round moving accuracy of every drift-stream tuning configuration of `algo`, one panel per seed."""
    base = read_config("base")
    labels = {job["label"] for job in tuning_jobs(base) if job["algo"] == algo}
    runs = {label: by_seed for (label, _), by_seed in collect("tuning").items() if label in labels}
    if not runs:
        return
    spec = base["tuning"]["drift"]
    chosen = base[algos.SECTION[algo]]
    selected = tuning_label(algo, chosen) if None not in chosen.values() else None
    fig, axes = plt.subplots(1, len(spec["seeds"]), figsize=(7, 2.2), sharey=True)
    for ax, seed in zip(axes, spec["seeds"]):
        for label, by_seed in sorted(runs.items()):
            if seed not in by_seed:
                continue
            ma = metrics.moving_accuracy(by_seed[seed]["correct"])
            blocks = np.arange(1, len(ma) + 1)
            if label == selected:
                draw(ax, blocks, ma, algo, linewidth=1.4, zorder=3, label=f"selected: {label}")
            else:
                ax.plot(blocks, ma, color="0.75", linestyle="-", linewidth=0.6, label="other configurations")
        mark_drifts(ax, spec["drift_every"], spec["T"])
        ax.set_title(f"{algo} tuning, seed {seed}")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("10k-round moving accuracy")
    legend_below(fig, axes[0], ncol=2)
    save(fig, f"tuning_{slug(algo)}")


def complete(runs, names, settings, seeds):
    return all(seed in runs.get((name, setting), {}) for name in names for setting in settings for seed in seeds)


def profile_accuracy(profile, names):
    """10k-round moving accuracy of `names` per setting: the seed mean, each seed as a thin line."""
    cfg, runs = view(profile)
    if not complete(runs, names, cfg["settings"], cfg["seeds"]):
        return
    fig, axes = plt.subplots(1, len(cfg["settings"]), figsize=(7, 2.4), sharey=True)
    for ax, (setting, drift_every) in zip(axes, cfg["settings"].items()):
        for name in names:
            curves = np.array([metrics.moving_accuracy(a["correct"]) for a in runs[name, setting].values()])
            blocks = np.arange(1, curves.shape[1] + 1)
            for curve in curves:
                draw(ax, blocks, curve, name, linewidth=0.3, alpha=0.4)
            draw(ax, blocks, curves.mean(axis=0), name, label=name)
        if drift_every:
            mark_drifts(ax, drift_every, cfg["T"])
        ax.set_title(f"{profile}, {setting} (n = {len(curves)} seeds)")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("10k-round moving accuracy")
    legend_below(fig, axes[0], ncol=len(names))
    save(fig, f"{profile}_accuracy")


def ablation_2x2():
    """10k-round moving accuracy of the four cells of the 2x2 ablation in the drift setting, seed means, dev and main."""
    names = ["NB3-clip", "NB3-clip+EXP3-FS", "NB3-clip+C1-alpha0", "NB3-clip+C1"]
    panels = [("dev", {**collect("dev"), **collect("ablation")}), ("main", collect("main"))]
    if not all((name, "drift") in runs for _, runs in panels for name in names):
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7, 2.4), sharey=True)
    for ax, (profile, runs) in zip(axes, panels):
        cfg = read_config(profile)
        for name in names:
            curves = np.array([metrics.moving_accuracy(a["correct"]) for a in runs[name, "drift"].values()])
            draw(ax, np.arange(1, curves.shape[1] + 1), curves.mean(axis=0), name, label=name)
        mark_drifts(ax, cfg["settings"]["drift"], cfg["T"])
        ax.set_title(f"{profile}, drift (n = {len(curves)} seeds)")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("10k-round moving accuracy")
    legend_below(fig, axes[0], ncol=len(names))
    save(fig, "ablation_2x2")


def cumulative(profile, names, regret, ylabel, name, formats=("pdf",)):
    """Seed-mean cumulative `regret` curves of `names` in each setting of `profile`."""
    cfg, runs = view(profile)
    if not complete(runs, names, cfg["settings"], cfg["seeds"]):
        return
    titles = {"stationary": "Stationary", "drift": "Labels shift every 500k rounds"}
    fig, axes = plt.subplots(1, len(cfg["settings"]), figsize=(7, 2.4), sharey=True)
    for ax, (setting, drift_every) in zip(axes, cfg["settings"].items()):
        for n in names:
            curves = np.array([regret(runs[n, setting][s]["correct"]) for s in cfg["seeds"]])
            draw(ax, np.arange(1, curves.shape[1] + 1), curves.mean(axis=0) / 1000, n, label=n)
        if drift_every:
            mark_drifts(ax, drift_every, cfg["T"])
        ax.set_title(f"{titles.get(setting, setting)} (n = {len(cfg['seeds'])} seeds)")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel(ylabel)
    legend_below(fig, axes[0], ncol=len(names))
    save(fig, name, formats)


def drift_recovery(profile="main", names=MAIN_METHODS[1:], before=100_000, after=400_000):
    """10k-round moving accuracy around each drift of the drift setting: the seed mean, and each seed as a thin
    line for NB3-clip and NB3-clip+C1."""
    cfg, runs = view(profile)
    if not complete(runs, names, ["drift"], cfg["seeds"]):
        return
    drifts = list(range(cfg["settings"]["drift"], cfg["T"], cfg["settings"]["drift"]))
    fig, axes = plt.subplots(1, len(drifts), figsize=(7, 2.4), sharey=True)
    for ax, d in zip(axes, drifts):
        lo, hi = (d - before) // 1000, (d + after) // 1000
        x = np.arange(lo + 1, hi + 1)
        for n in names:
            curves = np.array([metrics.moving_accuracy(runs[n, "drift"][s]["correct"])[lo:hi] for s in cfg["seeds"]])
            if n in ("NB3-clip", "NB3-clip+C1"):
                for curve in curves:
                    draw(ax, x, curve, n, linewidth=0.3, alpha=0.4)
            draw(ax, x, curves.mean(axis=0), n, label=n)
        ax.axvline(d / 1000, color="k", linestyle=":", linewidth=0.8)
        ax.set_title(f"Drift at {d // 1000}k (n = {len(cfg['seeds'])} seeds)")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("10k-round moving accuracy")
    legend_below(fig, axes[0], ncol=len(names))
    save(fig, "drift_recovery")


def saturation(profile="main", setting="stationary", names=("NB2", "NB3-raw", "NB3-clip", "NB3-clip+C1")):
    """Per-block fraction of saturated networks (DEVIATIONS entry 28), one panel per learning step; seed means."""
    cfg, runs = view(profile)
    if not complete(runs, names, [setting], cfg["seeds"]):
        return
    fig, axes = plt.subplots(1, len(LAMBDAS), figsize=(7, 2.2), sharey=True)
    for ax, lr in zip(axes, LAMBDAS):
        for n in names:
            curves = np.array([runs[n, setting][s][f"saturation_lr{lr}"] for s in cfg["seeds"]])
            draw(ax, np.arange(1, curves.shape[1] + 1), 100 * curves.mean(axis=0), n, label=n)
        ax.set_title(f"{profile}, {setting}, $\\lambda$ = {lr}")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("saturated networks (%)")
    legend_below(fig, axes[0], ncol=len(names))
    save(fig, f"saturation_{setting}")


def scenarios():
    """10k-round moving accuracy in each drift scenario of DEVIATIONS entry 44, seed means; gradual phase-ins shaded."""
    cfg = read_config("scenarios")
    runs = collect("scenarios")
    if not complete(runs, cfg["algos"], cfg["settings"], cfg["seeds"]):
        return
    fig, axes = plt.subplots(1, len(cfg["settings"]), figsize=(7, 2.4), sharey=True)
    for ax, (scenario, drift_every) in zip(axes, cfg["settings"].items()):
        for name in cfg["algos"]:
            curves = np.array([metrics.moving_accuracy(a["correct"]) for a in runs[name, scenario].values()])
            draw(ax, np.arange(1, curves.shape[1] + 1), curves.mean(axis=0), name, label=name)
        mark_drifts(ax, drift_every, cfg["T"])
        transition = cfg.get("drift", {}).get(scenario, {}).get("transition")
        if transition:
            for d in range(drift_every, cfg["T"], drift_every):
                ax.axvspan(d / 1000, (d + transition) / 1000, color="0.9", linewidth=0, zorder=0)
        ax.set_title(f"{scenario.capitalize()} drift (n = {len(curves)} seeds)")
        ax.set_xlabel("round (thousands)")
    axes[0].set_ylabel("10k-round moving accuracy")
    legend_below(fig, axes[0], ncol=len(cfg["algos"]))
    save(fig, "scenarios")


if __name__ == "__main__":
    if not RESULTS.exists():
        sys.exit("no results/ directory")
    smoke_accuracy()
    for algo in read_config("base")["tuning"]["drift"]["grids"]:
        drift_tuning(algo)
    profile_accuracy("dev", read_config("dev")["algos"])
    main_names = [name for name in COLORS if name in read_config("main")["algos"] and name not in ABLATION_CELLS]
    profile_accuracy("main", main_names)
    profile_accuracy("main10", main_names)
    ablation_2x2()
    scenarios()
    cumulative("main", PAPER_METHODS, metrics.reference_regret, "93%-reference regret (thousands)", "fig1_replica")
    cumulative("main", MAIN_METHODS, metrics.oracle_regret, "oracle regret (thousands)", "oracle_regret",
               formats=("pdf", "png"))
    drift_recovery()
    saturation()

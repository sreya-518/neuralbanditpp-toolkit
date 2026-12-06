#!/usr/bin/env python3
"""Redraw paper figures from portable, observed experiment summaries.

Quick use (no training or dataset download):
    python plot_paper_figures.py
    python plot_paper_figures.py --output-dir figures

Rebuild the portable inputs from completed raw experiment caches:
    python plot_paper_figures.py --export-from /path/to/results

Default inputs: plot_data/ next to this script.
Default outputs: figures/ next to this script, PNG and vector PDF at 300 dpi.
Each run retains its own 10,000-round block means, so online means and sample
standard deviations are recalculated rather than read from a rendered image.
Reproduction plots use individual seed-0 trajectories and probability histories.
No training modules are imported, and existing raw experiment files are read-only.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Save files without opening interactive plot windows.
import matplotlib.pyplot as plt


# Edit these settings to change appearance without changing the experiment data.
DPI = 300
BLOCK_SIZE = 10_000
COLORS = {
    "original": "#555555",
    "discounted": "#0072B2",
    "reset": "#D55E00",
    "exp3s": "#009E73",
}
LABELS = {
    "original": "Original",
    "discounted": "Discounted",
    "reset": "Reset",
    "exp3s": "EXP3.S",
}


def read_csv(path, required_columns):
    """Read a result table and check its schema before plotting."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Missing result table: {}".format(path))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("{} is missing columns: {}".format(path, sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("Empty result table: {}".format(path))
    return rows


def check_rewards(rewards, expected_length, path):
    """Reject incomplete or invalid reward arrays instead of plotting them."""
    if rewards.shape != (expected_length,):
        raise ValueError("{}: expected {} rewards, got {}".format(
            path, expected_length, rewards.shape))
    if not np.isfinite(rewards).all() or not np.isin(rewards, [0, 1]).all():
        raise ValueError("{}: rewards must contain finite zeros and ones".format(path))
    if expected_length % BLOCK_SIZE:
        raise ValueError("BLOCK_SIZE must divide the run length exactly")


def save_figure(fig, output_dir, stem):
    """Write both formats with names matching the Overleaf examples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for extension in ("png", "pdf"):
            target = output_dir / (stem + "." + extension)
            fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
            print("Saved: {}".format(target), flush=True)
    finally:
        plt.close(fig)


def plot_reproduction(results_dir, output_dir):
    """Seed-0 reward curves and model probabilities; no seed averaging."""
    runs = {}
    with np.load(results_dir / "reproduction.npz", allow_pickle=False) as saved:
        for setting in ("stationary", "abrupt"):
            block_rewards = saved[setting + "_block_rewards"]
            times = saved[setting + "_probability_rounds"]
            probabilities = saved[setting + "_model_probability_history"]
            changes = saved[setting + "_change_points"]
            if block_rewards.shape != (250,) or not np.isfinite(block_rewards).all():
                raise ValueError("Expected 250 complete reproduction reward blocks")
            if (times.ndim != 1 or probabilities.shape != (len(times), 15)
                    or len(times) < 2 or times[0] != 0 or times[-1] != 2_500_000
                    or not np.all(np.diff(times) > 0)
                    or not np.isfinite(probabilities).all()
                    or np.any(probabilities < 0) or np.any(probabilities > 1)
                    or not np.allclose(probabilities.sum(axis=1), 1.0)):
                raise ValueError("Invalid reproduction probability histories")
            expected_changes = (np.arange(500_000, 2_500_000, 500_000)
                                if setting == "abrupt" else np.array([], dtype=int))
            if not np.array_equal(changes, expected_changes):
                raise ValueError("Unexpected reproduction change points")
            runs[setting] = (block_rewards, times, probabilities, changes)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex="col",
                             constrained_layout=True)
    for column, setting in enumerate(("stationary", "abrupt")):
        block_rewards, times, probabilities, changes = runs[setting]
        x = np.arange(1, len(block_rewards) + 1) * BLOCK_SIZE / 1_000_000
        top, bottom = axes[:, column]
        top.plot(x, block_rewards, color=COLORS["discounted"], linewidth=1.1,
                 label="NeuralBandit2")
        top.axhline(1 / 7, color="gray", linestyle=":", linewidth=0.9,
                    label="Uniform random: 1/7")
        top.set_title("{} / seed 0".format(setting.capitalize()))
        top.set_ylim(0, 1)
        top.set_ylabel("Mean reward per 10,000 rounds")
        top.grid(alpha=0.2, linewidth=0.5)
        top.legend(loc="lower right", fontsize=6.5, frameon=False)
        heatmap = bottom.pcolormesh(times / 1_000_000, np.arange(15),
                                    probabilities.T, shading="nearest",
                                    cmap="viridis", vmin=0, vmax=1,
                                    rasterized=True)
        bottom.set_title("Model-selection probabilities")
        bottom.set_xlabel("Completed rounds (millions)")
        bottom.set_ylabel("Model ID")
        bottom.set_yticks([0, 3, 6, 9, 12, 14])
        bottom.set_xlim(0, 2.5)
        for change in changes:
            for ax in (top, bottom):
                ax.axvline(change / 1_000_000, color="#B22222", linestyle="--",
                           linewidth=0.7, alpha=0.7)
    fig.colorbar(heatmap, ax=list(axes[1, :]), label="Selection probability",
                 shrink=0.85, pad=0.025)
    save_figure(fig, output_dir, "reproduction_diagnostics")


def plot_mechanism(results_dir, output_dir):
    """Means and sample SDs over 20 seeds, computed from seed-level results."""
    path = results_dir / "mechanism_runs.csv"
    rows = read_csv(path, ("seed", "selector", "mean_reward", "post_change_reward"))
    order = ("original", "discounted", "reset")
    actual = [(row["selector"], int(row["seed"])) for row in rows]
    expected = {(selector, seed) for selector in order for seed in range(20)}
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Mechanism table must have each of 3 selectors x 20 seeds exactly once")

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=True)
    for ax, metric, title in zip(axes, ("mean_reward", "post_change_reward"),
                                 ("Overall", "Post-change")):
        for index, selector in enumerate(order):
            values = np.array([float(row[metric]) for row in rows
                               if row["selector"] == selector])
            if (not np.isfinite(values).all()
                    or np.any(values < 0) or np.any(values > 1)):
                raise ValueError("Invalid {} for {}".format(metric, selector))
            ax.errorbar(values.mean(), index, xerr=values.std(ddof=1),
                         fmt="o", markersize=5, color=COLORS[selector],
                         elinewidth=1.3, capsize=3, capthick=1.1, zorder=3)
        ax.set_title(title, pad=8)
        ax.set_xlim(0.3, 0.95)
        ax.set_xticks([0.4, 0.6, 0.8])
        ax.set_xlabel("Mean reward")
        ax.grid(axis="x", alpha=0.2, linewidth=0.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels([LABELS[selector] for selector in order])
        ax.set_ylim(2.5, -0.5)
    fig.text(0.59, 0.985, "20 seeds; error bars: 1 SD", ha="center", va="top",
             fontsize=7.2)
    fig.subplots_adjust(left=0.24, right=0.99, top=0.79, bottom=0.24, wspace=0.25)
    save_figure(fig, output_dir, "mechanism_summary")


def resolve_cache(recorded_path, results_dir):
    """Remap saved absolute paths to the chosen results directory after a move."""
    normalized = str(recorded_path).replace("\\", "/")
    if "/results/" in normalized:
        relative = normalized.rsplit("/results/", 1)[1]
    elif normalized.startswith("results/"):
        relative = normalized[len("results/"):]
    elif not Path(normalized).is_absolute():
        relative = normalized
    else:
        relative = None
    if relative is not None:
        path = (results_dir / relative).resolve()
        try:
            path.relative_to(results_dir.resolve())
        except ValueError:
            raise ValueError("Cached run path leaves the results directory")
        if path.is_file():
            return path
    # A copied results folder can have a different directory name or layout.
    matches = list(results_dir.rglob(Path(normalized).name))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("Multiple caches match {}; keep an unambiguous results tree".format(
            Path(normalized).name))
    raise FileNotFoundError("Missing cached run under {}: {}".format(
        results_dir, Path(normalized).name))


def plot_online(results_dir, output_dir):
    """Ten-seed block means +/- one sample SD for all six online conditions."""
    settings = ("stationary", "abrupt", "gradual")
    rules = ("ipw", "sgd")
    selectors = tuple(COLORS)
    with np.load(results_dir / "online_blocks.npz", allow_pickle=False) as saved:
        block_array = saved["block_rewards"]
        if (tuple(saved["settings"]) != settings or tuple(saved["updates"]) != rules
                or tuple(saved["selectors"]) != selectors
                or not np.array_equal(saved["seeds"], np.arange(100, 110))
                or int(saved["block_size"]) != BLOCK_SIZE
                or block_array.shape != (3, 2, 4, 10, 100)
                or not np.isfinite(block_array).all()
                or np.any(block_array < 0) or np.any(block_array > 1)):
            raise ValueError("Invalid online block data or incompatible dimensions")

    fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.25), sharex=True, sharey=True)
    for row_index, rule in enumerate(rules):
        for column_index, setting in enumerate(settings):
            ax = axes[row_index, column_index]
            for selector_index, selector in enumerate(selectors):
                blocks = block_array[column_index, row_index, selector_index]
                mean = blocks.mean(axis=0)
                spread = blocks.std(axis=0, ddof=1)
                x = np.arange(1, len(mean) + 1) * BLOCK_SIZE / 1_000_000
                ax.plot(x, mean, color=COLORS[selector], linewidth=1.05,
                        label=LABELS[selector], zorder=3)
                ax.fill_between(x, np.maximum(0, mean - spread),
                                np.minimum(1, mean + spread), color=COLORS[selector],
                                alpha=0.11, linewidth=0, zorder=2)
            if setting == "abrupt":
                ax.axvline(0.5, color="#555555", linestyle="--", linewidth=0.8, zorder=1)
            elif setting == "gradual":
                ax.axvspan(0.5, 0.6, color="#777777", alpha=0.12, zorder=1)
            ax.set_title("{} / {}".format(rule.upper(), setting), pad=5)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
            ax.grid(alpha=0.15, linewidth=0.5)
            if row_index == 1:
                ax.set_xlabel("Rounds (millions)")
            if column_index == 0:
                ax.set_ylabel("Mean reward")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.53, -0.005), columnspacing=1.7)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.945, bottom=0.15,
                        wspace=0.12, hspace=0.30)
    save_figure(fig, output_dir, "online_curves")


def export_plot_data(raw_dir, data_dir):
    """Extract exact block means and source provenance without running training."""
    raw_dir = Path(raw_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    sources = []

    def record_source(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        sources.append({"path": path.relative_to(raw_dir).as_posix(),
                        "sha256": digest.hexdigest()})

    reproduction = {}
    for setting in ("stationary", "abrupt"):
        path = raw_dir / "reproduction" / ("nb2_{}_T2500000_seed0.npz".format(setting))
        with np.load(path, allow_pickle=False) as saved:
            rewards = saved["rewards"]
            check_rewards(rewards, 2_500_000, path)
            reproduction[setting + "_block_rewards"] = rewards.reshape(-1, BLOCK_SIZE).mean(axis=1)
            for name in ("probability_rounds", "model_probability_history", "change_points"):
                reproduction[setting + "_" + name] = saved[name]
        record_source(path)
    np.savez_compressed(data_dir / "reproduction.npz", **reproduction)

    mechanism_path = raw_dir / "selector_mechanism" / "run_summary.csv"
    mechanism_rows = read_csv(mechanism_path, ("seed", "selector", "mean_reward", "post_change_reward"))
    with (data_dir / "mechanism_runs.csv").open("w", newline="", encoding="utf-8") as stream:
        names = ["seed", "selector", "mean_reward", "post_change_reward"]
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({name: row[name] for name in names} for row in mechanism_rows)
    record_source(mechanism_path)

    settings = ("stationary", "abrupt", "gradual")
    rules = ("ipw", "sgd")
    selectors = tuple(COLORS)
    seeds = tuple(range(100, 110))
    table = raw_dir / "selector_gradual" / "all_settings_runs.csv"
    rows = read_csv(table, ("setting", "neural_update", "selector", "seed", "result_path", "n_rounds"))
    expected = {(setting, rule, selector, seed) for setting in settings
                for rule in rules for selector in selectors for seed in seeds}
    actual = [(row["setting"], row["neural_update"], row["selector"], int(row["seed"])) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Expected all 240 unique completed online runs")
    if any(int(row["n_rounds"]) != 1_000_000 for row in rows):
        raise ValueError("Each online run must have 1,000,000 rounds")
    paths = {key: resolve_cache(row["result_path"], raw_dir) for key, row in zip(actual, rows)}
    if len(set(paths.values())) != 240:
        raise ValueError("Online runs must point to distinct caches")
    block_array = np.empty((3, 2, 4, 10, 100), dtype=np.float64)
    for i, setting in enumerate(settings):
        for j, rule in enumerate(rules):
            for k, selector in enumerate(selectors):
                for s, seed in enumerate(seeds):
                    path = paths[(setting, rule, selector, seed)]
                    with np.load(path, allow_pickle=False) as saved:
                        rewards = saved["rewards"]
                    check_rewards(rewards, 1_000_000, path)
                    block_array[i, j, k, s] = rewards.reshape(-1, BLOCK_SIZE).mean(axis=1)
                    record_source(path)
    record_source(table)
    np.savez_compressed(data_dir / "online_blocks.npz", block_rewards=block_array,
                        settings=np.array(settings), updates=np.array(rules),
                        selectors=np.array(selectors), seeds=np.array(seeds),
                        block_size=np.array(BLOCK_SIZE))
    artifacts = {}
    for name in ("reproduction.npz", "online_blocks.npz", "mechanism_runs.csv"):
        artifacts[name] = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
    manifest = {
        "format_version": 1,
        "block_size": BLOCK_SIZE,
        "online_dimensions": ["setting", "neural_update", "selector", "seed", "block"],
        "online_shape": [3, 2, 4, 10, 100],
        "online_seeds": list(seeds),
        "mechanism_seeds": list(range(20)),
        "reproduction_seed": 0,
        "plot_spread": "sample standard deviation across seeds (ddof=1), not a confidence interval",
        "scope": "Completed NB2/selector experiments only; no NB3 results are included.",
        "artifacts_sha256": artifacts,
        "source_files": sources,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Exported portable summaries from 242 reward caches and 2 CSV tables.", flush=True)


def verify_manifest(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported plot-data format")
    for name, expected_hash in manifest["artifacts_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid artifact filename in manifest")
        actual_hash = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Plot data failed integrity check: " + name)


def main(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=root / "plot_data",
                        help="Portable inputs; default: plot_data/ next to this script")
    parser.add_argument("--output-dir", type=Path, default=root / "figures",
                        help="Destination for six figures; default: figures/ next to this script")
    parser.add_argument("--export-from", type=Path,
                        help="Optional: rebuild portable inputs from an existing full results/ directory")
    parser.add_argument("--only", choices=("all", "reproduction", "mechanism", "online"), default="all")
    args = parser.parse_args(argv)
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if args.export_from is not None:
        export_plot_data(args.export_from, data_dir)
    verify_manifest(data_dir)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    print("Reading portable plot data: {}".format(data_dir), flush=True)
    for name, function in (("reproduction", plot_reproduction), ("mechanism", plot_mechanism),
                           ("online", plot_online)):
        if args.only in ("all", name):
            function(data_dir, output_dir)
    print("Done. No experiments were run.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        print("Plotting failed: {}".format(error), file=sys.stderr)
        sys.exit(1)

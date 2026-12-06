#!/usr/bin/env python3
"""Redraw the completed supplementary NB3 comparison without training.

    python plot_nb3_figure.py
    python plot_nb3_figure.py --output-dir figures

To rebuild the portable inputs from completed raw experiment caches:
    python plot_nb3_figure.py --export-from-results /path/to/results

Inputs preserve all 60 individual runs as nonoverlapping 10,000-round
reward means. Plot bands are across-seed sample SDs, not confidence intervals.
No experiment modules are imported. Raw results are read-only.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SETTINGS = ("stationary", "abrupt")
METHODS = ("NB2-original", "NB2-discounted", "NB3")
SEEDS = tuple(range(100, 110))
BLOCK, ROUNDS, CHANGE_AFTER = 10_000, 1_000_000, 500_000


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_inputs(results_dir, data_dir):
    """Validate complete run records and export only observed block means."""
    results_dir = Path(results_dir).resolve()
    table = results_dir / "nb3_comparison" / "run_summary.csv"
    with table.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    expected = {(s, m, seed) for s in SETTINGS for m in METHODS for seed in SEEDS}
    keys = [(r["setting"], r["method"], int(r["seed"])) for r in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Require all 20 NB3 runs and 40 matched NB2 runs")
    blocks = np.empty((2, 3, 10, 100), dtype=np.float64)
    sources = {str(table.relative_to(results_dir)): sha256(table)}
    for record in records:
        recorded = record["result_path"].replace("\\", "/")
        if "/results/" not in recorded:
            raise ValueError("Recorded cache path lacks the expected results/ component")
        cache = (results_dir / recorded.rsplit("/results/", 1)[1]).resolve()
        cache.relative_to(results_dir)
        with np.load(cache, allow_pickle=False) as saved:
            rewards = saved["rewards"]
        if rewards.shape != (ROUNDS,) or not np.isin(rewards, [0, 1]).all():
            raise ValueError("Invalid or incomplete reward cache: {}".format(cache))
        if not np.isclose(rewards.mean(), float(record["mean_reward"]), rtol=0, atol=1e-12):
            raise ValueError("Reward mean disagrees with run summary")
        i = SETTINGS.index(record["setting"])
        j = METHODS.index(record["method"])
        k = SEEDS.index(int(record["seed"]))
        blocks[i, j, k] = rewards.reshape(-1, BLOCK).mean(axis=1)
        sources[str(cache.relative_to(results_dir))] = sha256(cache)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "nb3_blocks.npz"
    np.savez_compressed(target, block_rewards=blocks, settings=np.array(SETTINGS),
                        methods=np.array(METHODS), seeds=np.array(SEEDS), block_size=BLOCK)
    manifest = {
        "description": "Completed IPW NB3 supplement; observed block rewards, not synthetic data",
        "shape": [2, 3, 10, 100],
        "axes": ["setting", "method", "seed", "10000-round block"],
        "settings": list(SETTINGS), "methods": list(METHODS), "seeds": list(SEEDS),
        "rounds_per_run": ROUNDS, "block_size": BLOCK,
        "abrupt_change_after": CHANGE_AFTER, "shading": "across-seed sample SD, ddof=1",
        "input_sha256": sha256(target), "raw_sources_sha256": sources,
    }
    (data_dir / "nb3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Exported complete NB3 plotting inputs:", target)


def plot(data_dir, output):
    path = data_dir / "nb3_blocks.npz"
    manifest = json.loads((data_dir / "nb3_manifest.json").read_text())
    if sha256(path) != manifest["input_sha256"]:
        raise ValueError("NB3 plotting data checksum does not match the manifest")
    with np.load(path, allow_pickle=False) as saved:
        values = saved["block_rewards"]
        if (tuple(saved["settings"]) != SETTINGS or tuple(saved["methods"]) != METHODS
                or tuple(saved["seeds"]) != SEEDS or int(saved["block_size"]) != BLOCK):
            raise ValueError("Unexpected plot axes")
    if (values.shape != (2, 3, 10, 100) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)):
        raise ValueError("Invalid block reward inputs")
    blocks = {(setting, method, seed): values[i, j, k]
              for i, setting in enumerate(SETTINGS)
              for j, method in enumerate(METHODS)
              for k, seed in enumerate(SEEDS)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # The completed notebook run inherited these paper-plot settings from
    # plot_results.py. Set them explicitly for standalone reproducibility.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    colors = {"NB2-original": "#555555", "NB2-discounted": "#0072B2", "NB3": "#009E73"}
    for ax, setting in zip(axes, ("stationary", "abrupt")):
        for method in METHODS:
            values = np.asarray([blocks[(setting, method, seed)] for seed in SEEDS])
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            rounds = np.arange(1, len(mean) + 1) * BLOCK
            ax.plot(rounds, mean, label=method, color=colors[method], linewidth=1)
            ax.fill_between(rounds, np.maximum(0, mean-sd), np.minimum(1, mean+sd),
                            color=colors[method], alpha=.12)
        if setting == "abrupt":
            ax.axvline(CHANGE_AFTER, color="black", linestyle="--", linewidth=.7)
        ax.set_title(setting.title())
        ax.set_xlabel("Completed rounds")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean reward / 10,000 rounds")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Supplementary IPW comparison: 10 seeds; shading = +/-1 SD", fontsize=9)
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        target = output / ("nb3_comparison." + extension)
        fig.savefig(target, dpi=300, bbox_inches="tight")
        print("Saved:", target)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "plot_data")
    parser.add_argument("--output-dir", type=Path, default=root / "figures")
    parser.add_argument("--export-from-results", type=Path)
    args = parser.parse_args()
    if args.export_from_results is not None:
        export_inputs(args.export_from_results, args.data_dir)
    plot(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

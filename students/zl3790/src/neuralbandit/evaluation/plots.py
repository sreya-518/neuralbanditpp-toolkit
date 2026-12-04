"""Replot saved benchmark results without loading data or training models.

Example from the project root:
    python -B -m neuralbandit.evaluation.plots --results results/stationary_short
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from neuralbandit.nonstationary.variants import VARIANTS, base_algorithm


METRICS = {
    "cumulative_reward": "Cumulative reward",
    "cumulative_accuracy": "Cumulative accuracy",
    "interval_accuracy": "Accuracy since previous checkpoint",
    "tail_accuracy": "Trailing-window accuracy",
    "oracle_regret": "Cumulative oracle regret (mistake count)",
}
LABELS = {"nb1": "NB1", "nb2": "NB2", "nb3": "NB3", "linucb": "LinUCB"}
COLORS = {"nb1": "#0072B2", "nb2": "#D55E00", "nb3": "#009E73", "linucb": "#CC79A7"}

SUFFIX_LABELS = {
    "full_replay": "Full history", "window_replay": "Uniform window", "decay_replay": "Age decay",
    "lstm_replay": "LSTM window", "lstm_reset": "LSTM reset", "lstm_replay_reset": "LSTM window + reset",
    "oracle_reset": "Known-drift reset (diagnostic)", "window_replay_reset": "Uniform window + LSTM reset",
}
LABELS.update({name: f"{LABELS[variant.base]} {SUFFIX_LABELS[name.split('_', 1)[1]]}"
               for name, variant in VARIANTS.items()})

def project_path(value: str | Path) -> Path:
    """Resolve relative paths from the project root, matching experiment scripts."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(__file__).resolve().parents[3] / path).resolve()


def _read_mean_csv(path: Path) -> list[dict]:
    """Convert a runner-generated mean CSV back into numeric records."""
    integer_fields = {"round", "interval_rounds", "tail_window_actual", "seed_count"}
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            {key: (value if key == "regret_reference" else
                   int(value) if key in integer_fields else float(value))
             for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def load_results(directory: str | Path) -> dict:
    """Read a completed experiment's manifest and saved mean curves.

    If mean CSVs were disabled or removed, reconstruct them from per-seed JSON
    results. Never invent missing runs or mix configurations from other folders.
    """
    directory = project_path(directory)
    with (directory / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
        raise ValueError("A complete schema-version-1 experiment manifest is required")
    if manifest.get("regret_reference") != "oracle":
        raise ValueError("Only oracle-regret results are supported")
    config = manifest["config"]
    algorithms = config["experiment"]["algorithms"]
    seeds = config["experiment"]["seeds"]
    if not algorithms or any(name not in LABELS for name in algorithms):
        raise ValueError("Manifest contains an unknown or empty algorithm list")
    if not seeds or len(set(seeds)) != len(seeds) or len(set(algorithms)) != len(algorithms):
        raise ValueError("Manifest algorithms and seeds must be nonempty and distinct")
    expected = {(name, seed) for name in algorithms for seed in seeds}
    runs = manifest["runs"]
    if len(runs) != len(expected) or {(run["algorithm"], run["seed"]) for run in runs} != expected:
        raise ValueError("Manifest does not contain every requested algorithm/seed run")
    rounds = {run["rounds"] for run in runs}
    if len(rounds) != 1 or next(iter(rounds)) <= 0:
        raise ValueError("Completed runs must have the same positive length")
    actual_rounds = next(iter(rounds))
    drift_rounds = runs[0]["drift_rounds"]
    if any(run["drift_rounds"] != drift_rounds for run in runs):
        raise ValueError("Runs disagree on drift locations")
    for run in runs:
        if base_algorithm(run["algorithm"]) == "nb3" and run["nb3_selector_reward_rule"] != config["nb3"]["selector_reward_rule"]:
            raise ValueError("NB3 reward interpretation does not match the saved configuration")

    means = {}
    for name in algorithms:
        mean_path = directory / f"{name}_mean.csv"
        if mean_path.is_file():
            curve = _read_mean_csv(mean_path)
        else:
            from neuralbandit.evaluation.metrics import aggregate_curves
            per_seed = []
            for seed in seeds:
                with (directory / f"{name}_seed_{seed}.json").open(encoding="utf-8") as handle:
                    result = json.load(handle)
                if result["algorithm"] != name or result["seed"] != seed or result["config"] != config:
                    raise ValueError("Per-seed result does not match the experiment manifest")
                per_seed.append(result["curve"])
            curve = aggregate_curves(per_seed)
        previous = 0
        for point in curve:
            if point["round"] <= previous or point["seed_count"] != len(seeds):
                raise ValueError("Mean curve rounds or seed counts are invalid")
            if point["regret_reference"] != "oracle":
                raise ValueError("Mean curve uses an unsupported regret reference")
            if point["interval_rounds"] != point["round"] - previous:
                raise ValueError("Mean curve checkpoint intervals are inconsistent")
            if not 0 < point["tail_window_actual"] <= point["round"]:
                raise ValueError("Mean curve tail window is invalid")
            for metric in METRICS:
                mean, sem = point[f"{metric}_mean"], point[f"{metric}_sem"]
                if not math.isfinite(mean) or not math.isfinite(sem) or sem < 0:
                    raise ValueError("Mean curves must contain finite means and nonnegative SEMs")
                if "accuracy" in metric and not 0 <= mean <= 1:
                    raise ValueError("Accuracy means must lie in [0, 1]")
            previous = point["round"]
        if not curve or curve[-1]["round"] != actual_rounds:
            raise ValueError("Mean curve does not cover the completed run length")
        means[name] = curve
    grids = [tuple(point["round"] for point in curve) for curve in means.values()]
    if any(grid != grids[0] for grid in grids):
        raise ValueError("Algorithms must have aligned checkpoint rounds")
    return {"config": config, "mean_curves": means, "drift_rounds": drift_rounds}


def build_figure(results: dict, metric: str):
    """Build one comparison figure with labeled axes and mean +/- one SEM.

    Matplotlib is imported lazily. No interactive windows are opened. Single-seed
    runs show a line without an uncertainty band. This function does not save.
    """
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    from matplotlib.figure import Figure

    config = results["config"]
    curves = results["mean_curves"]
    seed_count = len(config["experiment"]["seeds"])
    fig = Figure(figsize=(9, 5.8))
    ax = fig.subplots()
    final_round = max(curve[-1]["round"] for curve in curves.values())
    for name, curve in curves.items():
        rounds = [point["round"] for point in curve]
        means = [point[f"{metric}_mean"] for point in curve]
        errors = [point[f"{metric}_sem"] for point in curve]
        label = LABELS[name]
        if base_algorithm(name) == "nb3":
            label += f" ({config['nb3']['selector_reward_rule']})"
        ax.plot(rounds, means, label=label, color=COLORS.get(name),
                linewidth=1.8, marker="o" if len(rounds) == 1 else None)
        if seed_count > 1:
            lower = [mean - error for mean, error in zip(means, errors)]
            upper = [mean + error for mean, error in zip(means, errors)]
            if "accuracy" in metric:
                lower = [max(0., value) for value in lower]
                upper = [min(1., value) for value in upper]
            ax.fill_between(rounds, lower, upper, color=COLORS.get(name), alpha=.15)
    for index, round_ in enumerate(results["drift_rounds"]):
        ax.axvline(round_, color="#666666", linestyle="--", linewidth=.9,
                   label="First round after label shift" if index == 0 else None)
    mode = "Stationary" if config["environment"]["mode"] == "stationary" else "Abrupt drift"
    ax.set_title(f"{mode}: {METRICS[metric]} ({seed_count} seed{'s' if seed_count != 1 else ''})")
    ax.set_xlabel("Online round (time step)")
    ax.set_ylabel(METRICS[metric])
    ax.set_xlim(0, final_round)
    if "accuracy" in metric:
        ax.set_ylim(0, 1)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(alpha=.25)
    ax.legend(loc="best", fontsize=9)
    notes = ["Mean +/- 1 SEM across seeds." if seed_count > 1 else "One seed; no uncertainty band."]
    if metric == "oracle_regret":
        notes.append("Oracle reference: T - cumulative reward; differs from the paper's offline reference.")
    if metric == "tail_accuracy":
        requested = config["evaluation"]["tail_window"]
        actual = min(curve[-1]["tail_window_actual"] for curve in curves.values())
        notes.append(f"Trailing window: min(t, {requested:,}) rounds; final actual window: {actual:,} rounds.")
    if metric == "interval_accuracy":
        notes.append("Each point summarizes its preceding interval; the final interval may be shorter.")
    fig.text(.5, .025, "\n".join(notes), ha="center", va="bottom", fontsize=9)
    fig.subplots_adjust(left=.12, right=.97, top=.89, bottom=.21)
    return fig


def plot_results(
    directory: str | Path,
    *,
    output_dir: str | Path | None = None,
    metrics: list[str] | None = None,
    formats: list[str] | None = None,
) -> list[Path]:
    """Save figures from existing results into a new directory, without training."""
    source = project_path(directory)
    destination = source / "plots" if output_dir is None else project_path(output_dir)
    chosen_metrics = list(METRICS) if metrics is None else list(metrics)
    chosen_formats = ["png"] if formats is None else list(formats)
    if not chosen_metrics or len(set(chosen_metrics)) != len(chosen_metrics) or any(m not in METRICS for m in chosen_metrics):
        raise ValueError("Choose distinct supported metrics")
    if not chosen_formats or len(set(chosen_formats)) != len(chosen_formats) or any(f not in ("png", "pdf") for f in chosen_formats):
        raise ValueError("Choose distinct formats from png and pdf")
    if destination.exists():
        raise FileExistsError(f"Plot directory already exists; choose another output_dir: {destination}")
    results = load_results(source)
    destination.mkdir(parents=True, exist_ok=False)
    saved = []
    for metric in chosen_metrics:
        fig = build_figure(results, metric)
        try:
            for format_ in chosen_formats:
                path = destination / f"{metric}.{format_}"
                fig.savefig(path, format=format_, dpi=160)
                saved.append(path)
        finally:
            fig.clear()
    return saved


def track5_reward_figure(rows, window):
    """Show drift-relative reward means with one sample SD across seeds."""
    from matplotlib.figure import Figure
    import numpy as np

    figure = Figure(figsize=(9, 5.5), layout="constrained")
    ax = figure.subplots()
    for name in dict.fromkeys(row["algorithm"] for row in rows):
        points = sorted((r for r in rows if r["algorithm"] == name), key=lambda r: r["offset"])
        times = [point["offset"] + (window - 1) / 2 for point in points]
        means = np.array([p["mean"] for p in points])
        deviations = np.array([p["sd"] or 0 for p in points])
        line, = ax.plot(times, means, label=LABELS[name], linewidth=1.5)
        if any(p["seed_count"] > 1 for p in points):
            ax.fill_between(times, np.clip(means - deviations, 0, 1),
                            np.clip(means + deviations, 0, 1), color=line.get_color(), alpha=.08)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
    variability = "mean ± 1 seed SD" if any(row["seed_count"] > 1 for row in rows) else "one seed"
    ax.set(title=f"Reward around label drift ({window:,}-round blocks, {variability})",
           xlabel="Rounds relative to the first new mapping", ylabel="Mean observed reward", ylim=(0, 1))
    ax.grid(axis="y", alpha=.25)
    ax.legend(ncol=2, fontsize=8.5, loc="upper right")
    return figure


def track5_paired_figure(pairs, post_window):
    """Plot each paired seed and the seed mean, where negative favors treatment."""
    from matplotlib.figure import Figure
    import numpy as np

    comparisons = list(dict.fromkeys((r["treatment"], r["reference"]) for r in pairs))
    figure = Figure(figsize=(9, max(3.5, .45 * len(comparisons) + 1.5)), layout="constrained")
    ax = figure.subplots()
    for row, (treatment, reference) in enumerate(comparisons):
        values = [p["delta"] for p in pairs if (p["treatment"], p["reference"]) == (treatment, reference)]
        offsets = np.linspace(-.13, .13, len(values)) if len(values) > 1 else [0.0]
        ax.scatter(values, row + np.asarray(offsets), s=20, color="#5196bb", label="Paired seeds" if row == 0 else None)
        ax.scatter(float(np.mean(values)), row, s=27, marker="D", color="#16334d", label="Mean" if row == 0 else None)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(comparisons)), [f"{LABELS[a]} − {LABELS[b]}" for a, b in comparisons], fontsize=8)
    ax.invert_yaxis()
    ax.set(title=f"Paired oracle regret in the first {post_window:,} post-drift rounds",
           xlabel="Treatment minus reference, mistakes (negative favors treatment)")
    ax.grid(axis="x", alpha=.25)
    ax.legend(fontsize=8)
    return figure


def track5_mechanism_figure(series, seed):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 7), layout="constrained")
    entropy, age, score = figure.subplots(3, 1, sharex=True)
    for name, data in series.items():
        if data["entropy"]:
            line, = entropy.plot(*zip(*data["entropy"]), label=LABELS[name], linewidth=1.25)
            if data["resets"]:
                entropy.scatter(*zip(*data["resets"]), color=line.get_color(), marker="x", s=45, zorder=3)
        if data["age"]:
            age.plot(*zip(*data["age"]), label=LABELS[name], linewidth=1.25)
        if data["score"]:
            line, = score.plot(*zip(*data["score"]), label=LABELS[name], linewidth=1.25)
            if data["alarms"]:
                score.scatter(*zip(*data["alarms"]), color=line.get_color(), marker="v", s=28, zorder=3)
    thresholds = {d["threshold"] for d in series.values() if d["threshold"] is not None}
    for threshold in thresholds:
        score.axhline(threshold, color="#888888", linewidth=.75, linestyle=":", label=f"Threshold {threshold:g}")
    for ax in (entropy, age, score):
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.grid(axis="y", alpha=.25)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(ncol=2, fontsize=7.5, loc="best")
    entropy.set_ylabel("Normalized EXP3 entropy (× reset)")
    age.set_ylabel("Replay age (rounds)")
    score.set(ylabel="LSTM score (▼ alarm)", xlabel="Rounds relative to the first new mapping")
    figure.suptitle(f"Selector, replay and detector around the first drift (seed {seed})")
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replot saved results without retraining.")
    parser.add_argument("--results", type=Path, required=True, help="Completed experiment directory.")
    parser.add_argument("--output-dir", type=Path, help="New plot directory (default: RESULTS/plots).")
    parser.add_argument("--metrics", nargs="+", choices=tuple(METRICS))
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"))
    args = parser.parse_args(argv)
    paths = plot_results(args.results, output_dir=args.output_dir, metrics=args.metrics, formats=args.formats)
    for path in paths:
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

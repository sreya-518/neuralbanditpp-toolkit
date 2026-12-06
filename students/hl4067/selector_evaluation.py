"""Frozen-parameter evaluation of the NB2 selector study.

Uses the unchanged nb2_experiments.py and selected_parameters.json produced by
development tuning. No hyperparameters are selected from evaluation outcomes.
Ten new seeds cover stream order and initialization on the SAME dataset, not
held-out examples. Gradual drift and external algorithm baselines are separate
experiments; they are not included in this core comparison.

The low-level runner retains its legacy 'development_comparison' run_type in
NPZ files. Evaluation membership and frozen settings are recorded explicitly in
evaluation_protocol.json and run_summary.csv without changing that runner.

Requires Python >=3.9, NumPy, pandas, and matplotlib. Import has no side effects.
"""

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import nb2_experiments as experiments


SETTINGS = ("abrupt", "stationary")
RULES = ("ipw", "sgd")
SELECTORS = ("original", "discounted", "reset")
SEEDS = tuple(range(100, 110))
ROUNDS = 1_000_000
CHANGE_INTERVAL = 500_000
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_RESAMPLES = 10_000
POST_METRIC = "mean_first_100k_after_change"


def _write_text(path, text):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _read_choices(path):
    raw = Path(path).read_bytes()
    document = json.loads(raw)
    protocol = document["protocol"]
    reserved = protocol["reserved_evaluation_seeds"]
    if reserved != list(SEEDS) or set(reserved) & set(protocol["development_seeds"]):
        raise ValueError("Expected ten reserved evaluation seeds, disjoint from tuning.")
    conditions = document["selected_conditions"]
    keys = [(c["neural_update"], c["selector"]) for c in conditions]
    if len(keys) != 6 or set(keys) != {(r, s) for r in RULES for s in SELECTORS}:
        raise ValueError("Expected exactly six frozen conditions.")
    for condition in conditions:
        params = condition["parameters"]
        selector = condition["selector"]
        if selector == "original" and params:
            raise ValueError("The original selector must not have memory parameters.")
        if selector == "discounted":
            if set(params) != {"discount_half_life"} or params["discount_half_life"] not in protocol["discount_half_lives"]:
                raise ValueError("Discount parameters must come from the declared grid.")
        if selector == "reset":
            if set(params) != {"reset_period"} or params["reset_period"] not in protocol["reset_periods"]:
                raise ValueError("Reset parameters must come from the declared grid.")
    return document, hashlib.sha256(raw).hexdigest()


def summarize_results(records, *, settings=SETTINGS, seeds=SEEDS):
    """Compute seed-level summaries and unadjusted paired bootstrap intervals."""
    runs = pd.DataFrame(records)
    expected = {(setting, rule, selector, seed)
                for setting in settings for rule in RULES
                for selector in SELECTORS for seed in seeds}
    actual = list(runs[["setting", "neural_update", "selector", "seed"]]
                  .itertuples(index=False, name=None))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Summaries require a complete, unique set of paired runs.")
    if not np.isfinite(runs[["mean_reward", "final_window_reward"]].to_numpy()).all():
        raise ValueError("Overall and final-window rewards must be finite.")
    abrupt = runs[runs["setting"] == "abrupt"]
    if not np.isfinite(abrupt[POST_METRIC].to_numpy()).all():
        raise ValueError("Abrupt-run post-change rewards must be finite.")

    summary = runs.groupby(["setting", "neural_update", "selector"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        overall_mean=("mean_reward", "mean"),
        overall_std=("mean_reward", "std"),
        post_change_mean=(POST_METRIC, "mean"),
        post_change_std=(POST_METRIC, "std"),
        final_window_mean=("final_window_reward", "mean"),
        final_window_std=("final_window_reward", "std"),
        mean_runtime_seconds=("elapsed_seconds", "mean"),
    )
    comparisons = []
    for setting in settings:
        for rule in RULES:
            subset = runs[(runs.setting == setting) & (runs.neural_update == rule)]
            metrics = ["mean_reward", "final_window_reward"]
            if setting == "abrupt":
                metrics.append(POST_METRIC)
            for metric in metrics:
                paired = subset.pivot(index="seed", columns="selector", values=metric)
                paired = paired.loc[list(seeds), list(SELECTORS)]
                for left, right in [("discounted", "original"),
                                    ("discounted", "reset"), ("reset", "original")]:
                    difference = (paired[left] - paired[right]).to_numpy()
                    # Each draw resamples complete paired runs, never time steps.
                    rng = np.random.default_rng(BOOTSTRAP_SEED)
                    indices = rng.integers(0, len(seeds),
                                           size=(BOOTSTRAP_RESAMPLES, len(seeds)))
                    samples = difference[indices].mean(axis=1)
                    low, high = np.quantile(samples, [0.025, 0.975])
                    primary = (setting == "abrupt" and rule == "ipw"
                               and metric == POST_METRIC
                               and (left, right) == ("discounted", "original"))
                    comparisons.append({
                        "setting": setting, "neural_update": rule, "metric": metric,
                        "comparison": f"{left} minus {right}", "n_seeds": len(seeds),
                        "mean_difference": float(difference.mean()),
                        "ci_95_low": float(low), "ci_95_high": float(high),
                        "primary_comparison": primary,
                        "interval_method": "Paired seed-level percentile bootstrap",
                        "multiplicity_adjustment": "None; marginal intervals",
                        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    })
    return summary, pd.DataFrame(comparisons)


def plot_learning_curves(records, output_path):
    """Plot mean block rewards with one across-seed standard deviation."""
    import matplotlib.pyplot as plt

    runs = pd.DataFrame(records)
    block_size = 10_000
    colors = {"original": "#555555", "discounted": "#0072B2", "reset": "#D55E00"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    for row, rule in enumerate(RULES):
        for column, setting in enumerate(SETTINGS):
            ax = axes[row, column]
            for selector in SELECTORS:
                subset = runs[(runs.neural_update == rule) & (runs.setting == setting)
                              & (runs.selector == selector)].sort_values("seed")
                blocks = []
                for path in subset.result_path:
                    with np.load(path, allow_pickle=False) as saved:
                        reward = saved["rewards"]
                    if len(reward) != ROUNDS:
                        raise ValueError("Unexpected reward-array length in plot input.")
                    blocks.append(reward.reshape(-1, block_size).mean(axis=1))
                blocks = np.asarray(blocks)
                mean, spread = blocks.mean(axis=0), blocks.std(axis=0, ddof=1)
                rounds = np.arange(1, len(mean) + 1) * block_size
                ax.plot(rounds, mean, label=selector.title(), color=colors[selector])
                ax.fill_between(rounds, np.maximum(0, mean-spread),
                                np.minimum(1, mean+spread), alpha=0.12,
                                color=colors[selector])
            if setting == "abrupt":
                ax.axvline(CHANGE_INTERVAL, color="black", linestyle="--", alpha=0.5)
            ax.set_title(f"{rule.upper()} neural update / {setting}")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
            if row == 1:
                ax.set_xlabel("Completed rounds")
            if column == 0:
                ax.set_ylabel("Average reward per 10,000 rounds")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Frozen-parameter evaluation: 10 seeds; shading = mean +/- 1 SD")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(X, labels, *, quantile_thresholds,
                   selected_parameters_path="results/selector_tuning/selected_parameters.json",
                   output_dir="results/selector_evaluation", verbose=True):
    """Evaluate six frozen conditions in two environments with ten new seeds.

    Runs all 60 abrupt conditions first, then all 60 stationary conditions.
    Completed runs are cached. Rerun this function after an interruption; only
    the unfinished individual run needs to start again. No RNG checkpoint is
    claimed. Source/data/parameter changes cannot reuse an existing protocol.
    """
    X, labels = np.asarray(X), np.asarray(labels)
    thresholds = np.asarray(quantile_thresholds)
    if (X.ndim != 2 or X.shape[1] != 94 or len(X) == 0
            or labels.shape != (len(X),) or not np.isin(X, [0, 1]).all()):
        raise ValueError("Expected nonempty binary 94-feature contexts and matching labels.")
    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, range(7)).all():
        raise ValueError("Expected integer action labels in the range 0 to 6.")
    if thresholds.shape != (10, 4) or not np.isfinite(thresholds).all():
        raise ValueError("Expected finite thresholds with shape (10, 4).")

    frozen, parameters_hash = _read_choices(selected_parameters_path)
    development = frozen["protocol"]
    source_hash = hashlib.sha256(Path(experiments.__file__).read_bytes()).hexdigest()
    data_hash = experiments._array_hash(X, labels.astype(np.int64, copy=False), thresholds)
    if source_hash != development["experiment_source_sha256"]:
        raise ValueError("The neural/selector implementation changed after tuning.")
    if data_hash != development["data_sha256"]:
        raise ValueError("Data or preprocessing changed after tuning.")
    if (np.__version__ != development["numpy_version"]
            or platform.python_version() != development["python_version"]):
        raise ValueError("Use the same Python/NumPy environment as development tuning.")

    conditions = {(c["neural_update"], c["selector"]): c
                  for c in frozen["selected_conditions"]}
    protocol = {
        "protocol_version": "1.0.0", "stage": "frozen_parameter_evaluation",
        "seeds": list(SEEDS), "settings": list(SETTINGS), "n_rounds": ROUNDS,
        "abrupt_change_after_round": CHANGE_INTERVAL,
        "post_change_window_rounds": 100_000,
        "primary_comparison": "abrupt / ipw / discounted minus original / post-change reward",
        "secondary_analyses": "Reset comparisons, SGD sensitivity, overall and stationary reward",
        "interval_method": "95% paired percentile bootstrap over seeds; unadjusted",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "evaluation_scope": "New seeds on the same dataset, not held-out sample generalization",
        "selection_rule": "Read frozen development choices; no evaluation-based tuning",
        "selected_conditions": frozen["selected_conditions"],
        "selected_parameters_sha256": parameters_hash,
        "experiment_source_sha256": source_hash, "data_sha256": data_hash,
        "evaluation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(),
        "low_level_run_type_note": "Legacy development_comparison field; membership governed by this protocol",
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    protocol_path = directory / "evaluation_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Evaluation protocol changed; refusing to mix results.")
    else:
        _write_json(protocol_path, protocol)

    records = []
    total = len(SETTINGS) * len(SEEDS) * len(conditions)
    for setting in SETTINGS:
        for seed in SEEDS:
            for rule in RULES:
                for selector in SELECTORS:
                    condition = conditions[(rule, selector)]
                    if verbose:
                        print(f"\nEvaluation {len(records)+1}/{total}: {setting} / "
                              f"{rule} / {selector} / seed={seed}", flush=True)
                    result = experiments.run_selector_experiment(
                        X, labels, selector=selector, neural_update=rule, seed=seed,
                        n_rounds=ROUNDS,
                        change_interval=CHANGE_INTERVAL if setting == "abrupt" else None,
                        output_dir=directory / "runs", quantile_thresholds=thresholds,
                        probability_log_interval=1000, progress_interval=100_000,
                        verbose=verbose, **condition["parameters"]
                    )
                    records.append(dict(result, configuration=condition["configuration"],
                                        stage="frozen_parameter_evaluation"))
                    _write_text(directory / "run_summary.csv",
                                pd.DataFrame(records).to_csv(index=False))
        completed = [r for r in records if r["setting"] == setting]
        summary, paired = summarize_results(completed, settings=(setting,))
        _write_text(directory / f"summary_{setting}.csv", summary.to_csv(index=False))
        _write_text(directory / f"paired_{setting}.csv", paired.to_csv(index=False))

    summary, paired = summarize_results(records)
    _write_text(directory / "aggregate_summary.csv", summary.to_csv(index=False))
    _write_text(directory / "paired_comparisons.csv", paired.to_csv(index=False))
    plot_learning_curves(records, directory / "learning_curves.png")
    if verbose:
        print(f"\nCompleted all {total} evaluation runs.", flush=True)
        print(f"Results saved: {directory.resolve()}", flush=True)
    return pd.DataFrame(records), summary, paired

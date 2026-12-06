"""Development-only tuning for the NB2 selector study.

Place this file beside nb2_experiments.py. Import run_tuning from a notebook
containing X_binary, y, and quantile_thresholds. Importing never starts a run.

This is a protocol fixed after exploratory pilots, not a preregistration made
before any data were inspected. Seed 10 pilot runs are deliberately reusable.
New evaluation seeds measure robustness to stream order and initialization on
the same Covertype benchmark; they are not a held-out sample split.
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


DEVELOPMENT_SEEDS = (10, 11, 12)
RESERVED_EVALUATION_SEEDS = tuple(range(100, 110))
HALF_LIVES = (10_000, 50_000, 200_000)
RESET_PERIODS = (30_000, 150_000, 600_000)
PRIMARY_METRIC = "mean_first_100k_after_change"


def _atomic_text(path, text):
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


def _json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _candidates():
    candidates = [("original", "original", {})]
    candidates += [
        ("discounted", f"half_life_{value}", {"discount_half_life": value})
        for value in HALF_LIVES
    ]
    candidates += [
        ("reset", f"reset_period_{value}", {"reset_period": value})
        for value in RESET_PERIODS
    ]
    return candidates


def _select_complete_grid(rows):
    """Select within each neural rule, using seed means rather than best runs."""
    runs = pd.DataFrame(rows)
    keys = ["neural_update", "selector", "configuration"]
    expected = {
        (rule, selector, name, seed)
        for rule in ("ipw", "sgd")
        for selector, name, _ in _candidates()
        for seed in DEVELOPMENT_SEEDS
    }
    actual = list(runs[keys + ["seed"]].itertuples(index=False, name=None))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Selection requires the complete grid with no duplicate runs.")
    metrics = [PRIMARY_METRIC, "mean_reward", "final_window_reward"]
    if not np.isfinite(runs[metrics].to_numpy()).all():
        raise ValueError("Selection metrics must all be finite.")

    summary = runs.groupby(keys, as_index=False).agg(
        n_seeds=("seed", "nunique"),
        post_change_mean=(PRIMARY_METRIC, "mean"),
        post_change_std=(PRIMARY_METRIC, "std"),
        overall_mean=("mean_reward", "mean"),
        overall_std=("mean_reward", "std"),
        final_window_mean=("final_window_reward", "mean"),
    )
    options = {name: params for _, name, params in _candidates()}
    selected = []
    for rule in ("ipw", "sgd"):
        for selector in ("original", "discounted", "reset"):
            subset = summary[
                (summary["neural_update"] == rule)
                & (summary["selector"] == selector)
            ].sort_values(
                ["post_change_mean", "overall_mean", "configuration"],
                ascending=[False, False, True],
                kind="stable",
            )
            best = subset.iloc[0]
            selected.append({
                "neural_update": rule,
                "selector": selector,
                "configuration": best["configuration"],
                "parameters": dict(options[best["configuration"]]),
                "development_post_change_mean": float(best["post_change_mean"]),
                "development_overall_mean": float(best["overall_mean"]),
            })
    return runs, summary, selected


def run_tuning(X, labels, *, quantile_thresholds,
               output_dir="results/selector_tuning",
               cache_dir="results/selector_pilot", verbose=True):
    """Run 42 conditions, reusing exact completed caches, then freeze choices.

    The original selector has no memory parameter. Each alternative receives
    three candidate values and three development seeds under each neural rule.
    No evaluation runs are executed here. Interruptions keep completed run
    files; rerunning reloads them and restarts any unfinished individual run.
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    thresholds = np.asarray(quantile_thresholds)
    if X.ndim != 2 or X.shape[1] != 94 or labels.shape != (len(X),):
        raise ValueError("Expected 94-feature contexts with matching labels.")
    if not np.isfinite(X).all() or not np.isin(X, [0, 1]).all():
        raise ValueError("Encoded contexts must be finite and binary.")
    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, range(7)).all():
        raise ValueError("Expected integer labels in the range 0 to 6.")
    if thresholds.shape != (10, 4) or not np.isfinite(thresholds).all():
        raise ValueError("Expected finite quantile thresholds with shape (10, 4).")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {
        "protocol_version": "1.0.0",
        "purpose": "Development tuning after exploratory pilots",
        "benchmark": "Covertype with caller-supplied quantile preprocessing",
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "reserved_evaluation_seeds": list(RESERVED_EVALUATION_SEEDS),
        "n_rounds": 1_000_000,
        "change_interval": 500_000,
        "neural_updates": ["ipw", "sgd"],
        "discount_half_lives": list(HALF_LIVES),
        "reset_periods": list(RESET_PERIODS),
        "primary_selection_metric": PRIMARY_METRIC,
        "selection_rule": "Maximize the unrounded mean over all development seeds",
        "tie_breakers": ["Higher overall reward", "Configuration name ascending"],
        "selection_scope": "Choose separately for each neural update rule",
        "stationary_performance": "Not optimized here; must be evaluated separately",
        "reset_schedule": "Fixed periods from round zero; no change-point signal",
        "seed_10_status": "Previously inspected exploratory runs may be reused",
        "evaluation_scope": "New seeds on the same dataset, not held-out samples",
        "data_sha256": experiments._array_hash(
            X, labels.astype(np.int64, copy=False), thresholds
        ),
        "experiment_source_sha256": hashlib.sha256(
            Path(experiments.__file__).read_bytes()
        ).hexdigest(),
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }
    protocol_path = directory / "tuning_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Protocol or data changed. Use a new output directory.")
    else:
        _atomic_text(protocol_path, _json_text(protocol))

    records = []
    total = 2 * len(_candidates()) * len(DEVELOPMENT_SEEDS)
    for seed in DEVELOPMENT_SEEDS:
        for rule in ("ipw", "sgd"):
            for selector, name, parameters in _candidates():
                if verbose:
                    print(f"\nCondition {len(records) + 1}/{total}: "
                          f"{rule} / {name} / seed={seed}", flush=True)
                row = experiments.run_selector_experiment(
                    X, labels, neural_update=rule, selector=selector, seed=seed,
                    n_rounds=1_000_000, change_interval=500_000,
                    quantile_thresholds=thresholds, output_dir=cache_dir,
                    probability_log_interval=1000, progress_interval=100_000,
                    verbose=verbose, **parameters
                )
                records.append(dict(row, configuration=name))
                _atomic_text(
                    directory / "tuning_runs.csv",
                    pd.DataFrame(records).to_csv(index=False),
                )

    runs, summary, selected = _select_complete_grid(records)
    _atomic_text(directory / "tuning_summary.csv", summary.to_csv(index=False))
    frozen = {
        "status": "Fixed for future evaluation; scores below are development only",
        "protocol": protocol,
        "selected_conditions": selected,
    }
    _atomic_text(directory / "selected_parameters.json", _json_text(frozen))
    if verbose:
        print(f"\nCompleted all {total} development runs.", flush=True)
        print(f"Frozen parameters saved: "
              f"{(directory / 'selected_parameters.json').resolve()}", flush=True)
    return runs, summary, pd.DataFrame(selected)

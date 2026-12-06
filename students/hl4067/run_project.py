#!/usr/bin/env python3
"""Reproduce the primary abrupt-IPW comparison with one command.

python run_project.py                     # train 20 formal runs, ~1 hour locally
python run_project.py --mode plan         # display fixed protocol, no training
python run_project.py --mode verify       # check included tables and redraw figures
python run_project.py --mode smoke        # tiny synthetic runner/cache integration check

Default training uses the original frozen implementation and development-selected
half-life. It covers the paper's PRIMARY comparison, not every supplementary study.
Completed compatible runs in this command's output folder are reused; interrupted
individual runs restart. Verification reads published seed summaries and is not
a fresh experimental reproduction. No original reported results are overwritten.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import nb2_experiments as base


ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(100, 110))
SELECTORS = ("original", "discounted")
ROUNDS, CHANGE_AFTER, HALF_LIFE = 1_000_000, 500_000, 10_000
POST = "mean_first_100k_after_change"
BOOTSTRAP_SEED, RESAMPLES = 20261130, 10_000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_protocol():
    manifest = json.loads((ROOT / "source_hashes.json").read_text())
    for name, expected in manifest.items():
        if sha256(ROOT / name) != expected:
            raise ValueError("Frozen source hash differs: " + name)
    path = ROOT / "reported_results/selector_tuning/selected_parameters.json"
    choices = json.loads(path.read_text())
    dev = choices["protocol"]
    selected = [row for row in choices["selected_conditions"]
                if row["neural_update"] == "ipw" and row["selector"] == "discounted"]
    if (len(selected) != 1 or selected[0]["parameters"] != {"discount_half_life": HALF_LIFE}
            or dev["reserved_evaluation_seeds"] != list(SEEDS)
            or set(dev["development_seeds"]) & set(SEEDS)
            or dev["n_rounds"] != ROUNDS or dev["change_interval"] != CHANGE_AFTER
            or dev["experiment_source_sha256"] != sha256(base.__file__)):
        raise ValueError("The development-selected primary protocol differs")
    return {
        "scope": "Primary abrupt-IPW comparison only; no new hyperparameter tuning",
        "selectors": list(SELECTORS), "seeds": list(SEEDS), "n_runs": 20,
        "n_rounds": ROUNDS, "change_after_round": CHANGE_AFTER,
        "post_change_window": [500001, 600000], "discount_half_life": HALF_LIFE,
        "neural_update": "ipw", "action_exploration": 0.005, "model_exploration": 0.1,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": RESAMPLES,
        "data_sha256": dev["data_sha256"],
        "experiment_source_sha256": sha256(base.__file__),
        "selected_parameters_sha256": sha256(path),
    }


def encode_data(raw, labels):
    raw = np.asarray(raw)
    labels = np.asarray(labels, dtype=np.int64) - 1
    if raw.ndim != 2 or raw.shape[1] != 54 or len(raw) != len(labels):
        raise ValueError("Expected matching Covertype observations with 54 features")
    if not np.isfinite(raw).all() or not np.isin(raw[:, 10:], [0, 1]).all():
        raise ValueError("Invalid feature values")
    thresholds = np.quantile(raw[:, :10], [.2, .4, .6, .8], axis=0, method="linear").T
    X = np.zeros((len(labels), 94), dtype=np.uint8)
    rows = np.arange(len(labels))
    for j in range(10):
        X[rows, j * 5 + np.searchsorted(thresholds[j], raw[:, j], side="right")] = 1
    X[:, 50:] = raw[:, 10:].astype(np.uint8)
    return X, labels, thresholds


def primary_rows(frame):
    selected = frame[(frame.setting == "abrupt") & (frame.neural_update == "ipw")
                     & frame.selector.isin(SELECTORS)].copy()
    found = list(selected[["selector", "seed"]].itertuples(index=False, name=None))
    expected = {(method, seed) for method in SELECTORS for seed in SEEDS}
    if len(found) != 20 or set(found) != expected:
        raise ValueError("Expected 20 unique primary runs with seeds 100-109")
    if not selected.n_rounds.eq(ROUNDS).all():
        raise ValueError("Primary runs must have one million rounds each")
    metrics = selected[["mean_reward", "final_window_reward", POST]].to_numpy()
    if not np.isfinite(metrics).all() or np.any(metrics < 0) or np.any(metrics > 1):
        raise ValueError("Invalid reward summaries")
    return selected


def summarize(frame):
    frame = primary_rows(frame)
    aggregate = frame.groupby("selector", as_index=False).agg(
        n_seeds=("seed", "nunique"), overall_mean=("mean_reward", "mean"),
        overall_std=("mean_reward", "std"), post_change_mean=(POST, "mean"),
        post_change_std=(POST, "std"), final_window_mean=("final_window_reward", "mean"),
        final_window_std=("final_window_reward", "std"))
    paired = frame.pivot(index="seed", columns="selector", values=POST).loc[list(SEEDS)]
    differences = (paired["discounted"] - paired["original"]).to_numpy()
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 10, size=(RESAMPLES, 10))
    low, high = np.quantile(differences[draws].mean(axis=1), [.025, .975])
    contrast = pd.DataFrame([dict(
        setting="abrupt", neural_update="ipw", metric=POST,
        comparison="discounted minus original", n_seeds=10,
        mean_difference=float(differences.mean()), ci_95_low=float(low), ci_95_high=float(high),
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_resamples=RESAMPLES,
        interpretation="Paired seed-level percentile bootstrap; unadjusted")])
    return aggregate, contrast


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_summary(frame, output):
    aggregate, contrast = summarize(frame)
    atomic_text(output / "aggregate_summary.csv", aggregate.to_csv(index=False))
    atomic_text(output / "paired_comparisons.csv", contrast.to_csv(index=False))
    print(aggregate.to_string(index=False), flush=True)
    print(contrast[["mean_difference", "ci_95_low", "ci_95_high"]].to_string(index=False), flush=True)
    return aggregate, contrast


def train(protocol, output):
    from sklearn.datasets import fetch_covtype
    print("Training the 20 primary runs; completed compatible caches will be reused.", flush=True)
    print("Loading Covertype (downloaded into data/ if absent)...", flush=True)
    data = fetch_covtype(data_home=str(ROOT / "data"), shuffle=False)
    X, labels, thresholds = encode_data(data.data, data.target)
    if base._array_hash(X, labels, thresholds) != protocol["data_sha256"]:
        raise ValueError("Dataset/preprocessing hash differs from the reported experiment")
    recorded = dict(protocol, python_version=platform.python_version(),
                    numpy_version=np.__version__, runner_source_sha256=sha256(__file__))
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != recorded:
        raise ValueError("Existing primary-reproduction protocol differs; use a fresh --output-dir")
    atomic_text(protocol_path, json.dumps(recorded, indent=2, sort_keys=True) + "\n")
    records = []
    for selector in SELECTORS:
        for seed in SEEDS:
            records.append(base.run_selector_experiment(
                X, labels, selector=selector, neural_update="ipw", seed=seed,
                n_rounds=ROUNDS, change_interval=CHANGE_AFTER,
                discount_half_life=HALF_LIFE if selector == "discounted" else None,
                quantile_thresholds=thresholds, output_dir=output / "runs"))
            atomic_text(output / "run_summary.csv", pd.DataFrame(records).to_csv(index=False))
    save_summary(pd.DataFrame(records), output)
    print("Primary reproduction complete:", output, flush=True)
    print("This command does not rerun NB3, SGD, gradual drift, or development tuning.", flush=True)


def verify(output):
    print("VERIFY: reading included completed results; no fresh training or data download.", flush=True)
    folder = ROOT / "reported_results/selector_evaluation"
    frame = primary_rows(pd.read_csv(folder / "run_summary.csv"))
    aggregate, contrast = summarize(frame)
    old = pd.read_csv(folder / "aggregate_summary.csv")
    old = old[(old.setting == "abrupt") & (old.neural_update == "ipw")
              & old.selector.isin(SELECTORS)].set_index("selector")
    cols = ["overall_mean", "overall_std", "post_change_mean", "post_change_std",
            "final_window_mean", "final_window_std"]
    np.testing.assert_allclose(aggregate.set_index("selector").loc[list(SELECTORS), cols],
                               old.loc[list(SELECTORS), cols], rtol=0, atol=1e-12)
    old_pairs = pd.read_csv(folder / "paired_comparisons.csv")
    match = old_pairs[(old_pairs.setting == "abrupt") & (old_pairs.neural_update == "ipw")
                      & (old_pairs.metric == POST)
                      & (old_pairs.comparison == "discounted minus original")]
    if len(match) != 1:
        raise ValueError("Expected one reported primary paired contrast")
    cols = ["mean_difference", "ci_95_low", "ci_95_high"]
    np.testing.assert_allclose(contrast[cols], match[cols], rtol=0, atol=1e-12)
    save_summary(frame, output)
    print("PASS: included primary means, sample SDs, and paired interval agree.", flush=True)
    for script in ("plot_paper_figures.py", "plot_nb3_figure.py"):
        subprocess.run([sys.executable, str(ROOT / script), "--output-dir",
                        str(output / "figures")], check=True, cwd=str(ROOT))
    print("Verification and four-figure redraw complete:", output, flush=True)


def smoke():
    rng = np.random.default_rng(73)
    raw = np.column_stack([rng.normal(size=(30, 10)), rng.integers(0, 2, size=(30, 44))])
    X, labels, thresholds = encode_data(raw, np.arange(30) % 7 + 1)
    assert X.shape == (30, 94) and X.dtype == np.uint8
    np.testing.assert_array_equal(X[:, :50].reshape(30, 10, 5).sum(axis=2), 1)
    np.testing.assert_array_equal(X[:, 50:], raw[:, 10:])
    with tempfile.TemporaryDirectory(prefix="nb2_primary_smoke_") as directory:
        for selector in SELECTORS:
            options = dict(selector=selector, neural_update="ipw", seed=73,
                           n_rounds=200, change_interval=100,
                           discount_half_life=HALF_LIFE if selector == "discounted" else None,
                           quantile_thresholds=thresholds, output_dir=directory,
                           probability_log_interval=20, progress_interval=100, verbose=False)
            first = base.run_selector_experiment(X, labels, **options)
            saved = Path(first["result_path"])
            before = sha256(saved)
            second = base.run_selector_experiment(X, labels, **options)
            assert first == second and sha256(saved) == before
            with np.load(saved, allow_pickle=False) as result:
                assert result["rewards"].shape == (200,)
                assert np.isin(result["rewards"], [0, 1]).all()
                np.testing.assert_allclose(first[POST], result["rewards"][100:200].mean())
    print("PASS: synthetic encoding, both actual runner paths, reward windows, and exact cache reuse.")
    print("Smoke results were temporary and are not formal experiment evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("train", "verify", "smoke", "plan"), default="train")
    parser.add_argument("--output-dir", type=Path,
                        help="New outputs only; default results/primary_reproduction or results/verification")
    args = parser.parse_args()
    protocol = frozen_protocol()
    if args.mode == "plan":
        print(json.dumps(protocol, indent=2, sort_keys=True))
        return
    if args.mode == "smoke":
        smoke()
        return
    default = "verification" if args.mode == "verify" else "primary_reproduction"
    output = (args.output_dir or ROOT / "results" / default).expanduser().resolve()
    # Never put generated files among the packaged, originally reported summaries.
    reported = (ROOT / "reported_results").resolve()
    if output == reported or reported in output.parents or output in reported.parents:
        raise ValueError("Choose a dedicated output directory outside reported_results")
    if args.mode == "verify":
        verify(output)
    else:
        train(protocol, output)


if __name__ == "__main__":
    main()

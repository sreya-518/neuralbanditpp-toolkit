"""Recalculate phase and per-class metrics from completed online runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_track5 import dataset_metadata, load_manifest, manifest_paths
from run_experiment import project_path, write_csv
from neuralbandit.runner import iter_trace_chunks


def run_feedback(path, run, original_labels, config):
    """Recover the correct action at each round and verify the saved rewards."""
    algorithm, seed, rounds = run["algorithm"], run["seed"], run["rounds"]
    index = path.parent / "artifacts" / f"{algorithm}_seed_{seed}" / "trace_index.json"
    environment = config["environment"]
    n_actions = config["data"]["n_actions"]
    changes = np.asarray(run["drift_rounds"], dtype=np.int64)
    targets, rewards = np.empty(rounds, dtype=np.int64), np.empty(rounds, dtype=np.uint8)
    digest, offset = sha256(), 0
    for block in iter_trace_chunks(index):
        records = np.asarray(block["record_index"], dtype="<u8")
        if (records >= len(original_labels)).any():
            raise ValueError(f"Out-of-range record index in {index}")
        digest.update(records.tobytes())
        stop = offset + len(records)
        if stop > rounds:
            raise ValueError(f"Trace length exceeds the manifest in {index}")
        new_mappings = np.searchsorted(changes, np.arange(offset + 1, stop + 1), side="right")
        expected = (original_labels[records] - environment["label_offset"]
                    + new_mappings * environment.get("drift_step", 0)) % n_actions
        if not np.array_equal(block["action"] == expected, block["reward"]):
            raise ValueError(f"Saved rewards disagree with the label mapping in {index}")
        targets[offset:stop], rewards[offset:stop] = expected, block["reward"]
        offset = stop
    if (offset != rounds or digest.hexdigest() != run["record_order_sha256"]
            or int(rewards.sum()) != run["summary"]["cumulative_reward"]):
        raise ValueError(f"Trace disagrees with the manifest in {index}")
    return targets, rewards


def intervals(rounds, changes):
    yield "full", None, 1, rounds
    if rounds >= 100_000:
        yield "last_100k", None, rounds - 99_999, rounds
    if not changes:
        for start in range(1, rounds + 1, 100_000):
            yield "stationary_block", None, start, min(start + 99_999, rounds)
        return
    yield "before_first_drift", changes[0], 1, changes[0] - 1
    for drift, end in zip(changes, [*(change - 1 for change in changes[1:]), rounds]):
        early_end = min(drift + 4_999, end)
        yield "first_5000_after_drift", drift, drift, early_end
        if early_end < end:
            yield "later_after_drift", drift, early_end + 1, end


def analyze(path, saved, labels, summaries, by_class):
    config = saved["config"]
    n_actions = config["data"]["n_actions"]
    label_offset = config["environment"]["label_offset"]
    for run in saved["runs"]:
        target, reward = run_feedback(path, run, labels, config)
        for phase, drift, first, last in intervals(run["rounds"], run["drift_rounds"]):
            subset = slice(first - 1, last)
            actual, won = target[subset], reward[subset]
            counts = np.bincount(actual, minlength=n_actions)
            correct = np.bincount(actual[won.astype(bool)], minlength=n_actions)
            recalls = [int(hit) / int(count) if count else None for hit, count in zip(correct, counts)]
            key = {
                "run_directory": str(path.parent), "environment": run["environment_mode"],
                "algorithm": run["algorithm"], "seed": run["seed"],
                "record_order_sha256": run["record_order_sha256"],
                "phase": phase, "drift_round": drift, "first_round": first, "last_round": last,
            }
            present = int(np.count_nonzero(counts))
            summaries.append({
                **key, "rounds": len(won), "correct": int(correct.sum()),
                "errors": len(won) - int(correct.sum()), "accuracy": float(won.mean()),
                "classes_observed": present,
                "balanced_accuracy": sum(recalls) / n_actions if present == n_actions else None,
            })
            by_class.extend({
                **key, "correct_action_label": a + label_offset, "rounds": int(counts[a]),
                "correct": int(correct[a]), "recall": recalls[a],
            } for a in range(n_actions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/covertype.npz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = project_path(args.output_dir)
    if destination.exists():
        parser.error("Choose a new output directory")
    with np.load(project_path(args.data), allow_pickle=False) as prepared:
        labels = prepared["labels"].astype(np.int64)
        metadata = json.loads(str(prepared["metadata"].item()))
    supplied_metadata = dataset_metadata({"data_metadata": metadata})
    summaries, by_class = [], []
    for path in manifest_paths(args.results):
        saved = load_manifest(path)
        if dataset_metadata(saved) != supplied_metadata:
            raise ValueError(f"Prepared dataset differs from the run manifest in {path}")
        analyze(path, saved, labels, summaries, by_class)
    destination.mkdir(parents=True)
    write_csv(destination / "phase_metrics.csv", summaries)
    write_csv(destination / "per_class_metrics.csv", by_class)
    print(f"Saved phase and per-class metrics to {destination}")


if __name__ == "__main__":
    main()

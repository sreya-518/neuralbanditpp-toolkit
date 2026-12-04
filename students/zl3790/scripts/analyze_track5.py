"""Build Track 5 metrics and plots from completed experiment manifests and traces."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from run_experiment import project_path, write_csv, write_json
from neuralbandit.evaluation.drift_metrics import aligned_reward_blocks, drift_metrics
from neuralbandit.evaluation.plots import track5_mechanism_figure, track5_paired_figure, track5_reward_figure
from neuralbandit.nonstationary.variants import NB2_MATRIX, NB3_TRANSFER
from neuralbandit.runner import ALGORITHM_NAMES, iter_trace_chunks


COMPARISONS = [
    (f"{base}{treatment}", f"{base}{reference}")
    for base in ("nb2", "nb3")
    for treatment, reference in (
        ("_full_replay", ""), ("_window_replay", ""), ("_window_replay", "_full_replay"),
        ("_decay_replay", "_window_replay"), ("_lstm_replay", "_window_replay"),
        ("_lstm_replay", "_decay_replay"), ("_lstm_reset", ""),
        ("_lstm_replay_reset", "_lstm_replay"), ("_lstm_replay_reset", "_lstm_reset"),
        ("_oracle_reset", ""), ("_window_replay_reset", "_window_replay"),
        ("_lstm_replay_reset", "_window_replay_reset"),
    )
]

METRICS = (
    "pre_mean_reward", "stationary_mean_reward", "cumulative_reward", "oracle_regret",
    "cumulative_accuracy", "tail_accuracy", "post_window_oracle_regret", "post_observed_oracle_regret",
    "recovery_fraction_confirmed", "recovery_rounds_when_confirmed", "recovery_observed_rounds",
    "alarm_hits", "alarm_misses", "extra_alarms", "mean_detection_delay",
    "stationary_false_alarms_per_10000", "rounds_per_second", "replay_records", "optimizer_steps",
    "detector_inference_seconds", "replay_seconds", "peak_sampled_rss_bytes", "checkpoint_bytes",
    "post_replay_mean_age", "post_pre_drift_replay_fraction", "reset_count",
    "added_accuracy", "added_loop_seconds",
)


def manifest_paths(inputs):
    paths = set()
    for root in inputs:
        root = project_path(root)
        if not root.is_dir():
            raise ValueError(f"Missing result directory: {root}")
        paths.update(root.rglob("manifest.json"))
    if not paths:
        raise ValueError("No completed experiment manifests found")
    return sorted(paths)


def load_manifest(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("schema_version") != 1 or saved.get("status") != "complete":
        raise ValueError(f"Expected a completed experiment manifest: {path}")
    experiment = saved["config"]["experiment"]
    expected = {(name, seed) for name in experiment["algorithms"] for seed in experiment["seeds"]}
    actual = {(run["algorithm"], run["seed"]) for run in saved["runs"]}
    if not expected or actual != expected or len(expected) != len(saved["runs"]):
        raise ValueError(f"Manifest does not contain the required runs: {path}")
    return saved


def reproduction_protocol(config):
    """Select settings that affect the original benchmark, independent of output paths."""
    return {
        **{key: config[key] for key in (
            "environment", "randomness", "neural", "committee", "nb1", "nb3", "linucb", "evaluation",
        )},
        "data": {**config["data"], "prepared_path": str(project_path(config["data"]["prepared_path"]))},
        "rounds": config["experiment"]["rounds"],
    }


def dataset_metadata(saved):
    # The archive's cache location can change without altering its raw data digest.
    return {key: value for key, value in saved["data_metadata"].items() if key != "source_path"}


def read_trace(root, run):
    directory = root / "artifacts" / f"{run['algorithm']}_seed_{run['seed']}"
    fields = defaultdict(list)
    digest = sha256()
    for block in iter_trace_chunks(directory / "trace_index.json"):
        digest.update(np.asarray(block["record_index"], dtype="<u8").tobytes())
        for key in ("reward", "replay_rounds", "detector_probability", "alarm", "reset_code", "selector_entropy"):
            if key in block:
                fields[key].append(block[key])
    arrays = {key: np.concatenate(values) for key, values in fields.items()}
    if digest.hexdigest() != run["record_order_sha256"] or len(arrays["reward"]) != run["rounds"]:
        raise ValueError("Trace order digest or length differs from the manifest")
    summary = run["summary"]
    if int(arrays["reward"].sum()) != summary["cumulative_reward"]:
        raise ValueError("Trace reward differs from the manifest")
    if float(arrays["reward"][-summary["tail_window_actual"]:].mean()) != summary["tail_accuracy"]:
        raise ValueError("Trace tail accuracy differs from the manifest")
    if "replay_rounds" in arrays:
        replay = arrays["replay_rounds"]
        if ((replay < 0) | (replay >= np.arange(1, len(replay) + 1)[:, None])).any():
            raise ValueError("Replay trace contains a current or future round")
        if int(np.count_nonzero(replay)) != run["track5"]["replay_records"]:
            raise ValueError("Replay trace count differs from the manifest")
    return arrays


def average(items):
    present = [value for value in items if value is not None]
    return fmean(present) if present else None


def dispersion(items):
    values = [value for value in items if value is not None]
    return {
        "mean": fmean(values) if values else None,
        "sd": stdev(values) if len(values) > 1 else None,
        "seed_count": len(values),
    }


def dimensions(config, run):
    track5 = config["track5"]
    return {
        "environment": config["environment"]["mode"], "rounds": run["rounds"],
        "schedule": ",".join(map(str, run["drift_rounds"])),
        "window_size": track5["replay"]["window_size"], "frequency": track5["replay"]["frequency"],
        "batch_size": track5["replay"]["batch_size"], "alpha": track5["replay"]["alpha"],
        "half_life": track5["replay"]["half_life"], "post_window": track5["metrics"]["post_window"],
    }


def evaluate(config, run, arrays):
    name = run["algorithm"]
    archived = "track5" not in run
    names = {"algorithm": name, "seed": run["seed"], "source": "reproduction" if archived else "track5"}
    rewards = arrays["reward"]
    schedule = run["drift_rounds"]
    detector = config["track5"]["detector"]
    uses_detector = bool(np.any(arrays.get("detector_probability", np.array([-1])) >= 0))
    alarms = (np.flatnonzero(arrays["alarm"]) + 1).tolist() if uses_detector else None
    if archived:
        steps = {"nb1": 1, "linucb": 0}.get(
            name, len(config["committee"]["hidden_widths"]) * len(config["committee"]["learning_rates"])
        )
        track = {
            "interaction_rounds": len(rewards), "replay_records": 0, "optimizer_steps": len(rewards) * steps,
            "detector_inference_seconds": 0.0, "replay_seconds": 0.0, "peak_sampled_rss_bytes": None,
            "checkpoint_bytes": None, "alarm_rounds": [], "reset_events": [],
            "reset_mode": "none", "replay_mode": "none",
        }
    else:
        track = run["track5"]
    if (alarms or []) != track["alarm_rounds"]:
        raise ValueError("Alarm trace differs from the manifest")
    reset_codes = arrays.get("reset_code", np.empty(0, dtype=np.uint8))
    expected_resets = [{"round": int(t), "effective_round": int(t + 1),
                        "reason": {1: "lstm_alarm", 2: "known_drift"}[int(reset_codes[t - 1])]}
                       for t in np.flatnonzero(reset_codes) + 1]
    if expected_resets != track["reset_events"]:
        raise ValueError("Reset trace differs from the manifest")
    settings = config["track5"]["metrics"]
    drifts, detection = drift_metrics(rewards, schedule, settings,
                                      alarms=alarms, replay_rounds=arrays.get("replay_rounds"))
    observed_pre = [row for row in drifts if row["pre_window_rounds"] == settings["pre_window"]]
    recovery = [row for row in drifts if row["recovery_status"] != "insufficient_reference"]
    recovered = [row["recovery_rounds"] for row in recovery if row["recovery_rounds"] is not None]
    primary = [row["post_window_oracle_regret"] for row in drifts]
    costs = {
        **names, "rounds_per_second": run["rounds_per_second"], "loop_seconds": run["loop_seconds"],
        **{key: track[key] for key in (
            "interaction_rounds", "replay_records", "optimizer_steps", "detector_inference_seconds",
            "replay_seconds", "peak_sampled_rss_bytes", "checkpoint_bytes"
        )},
        "detector_us_per_round": track["detector_inference_seconds"] * 1e6 / len(rewards) if uses_detector else None,
        **{key: run.get("continuation", {}).get(key) for key in (
            "continued_from_round", "added_rounds", "added_reward", "added_accuracy", "added_loop_seconds",
        )},
    }
    row = {
        **names,
        "nb3_reward_rule": run["nb3_selector_reward_rule"],
        "record_order_sha256": run["record_order_sha256"],
        "detector_sha256": detector.get("sha256") if uses_detector else None,
        "reset_mode": track["reset_mode"], "replay_mode": track["replay_mode"],
        "drifts": len(drifts), "complete_post_windows": sum(value is not None for value in primary),
        "pre_mean_reward": average(row["pre_mean_reward"] for row in observed_pre),
        "stationary_mean_reward": (
            float(rewards.mean()) if config["environment"]["mode"] == "stationary" else None
        ),
        "cumulative_reward": int(rewards.sum()), "cumulative_accuracy": float(rewards.mean()),
        "tail_accuracy": run["summary"]["tail_accuracy"], "tail_window": run["summary"]["tail_window_actual"],
        "oracle_regret": len(rewards) - int(rewards.sum()),
        "post_window_oracle_regret": fmean(primary) if primary and None not in primary else None,
        "post_observed_oracle_regret": average(row["post_observed_oracle_regret"] for row in drifts),
        "recovery_fraction_confirmed": len(recovered) / len(recovery) if recovery else None,
        "recovery_rounds_when_confirmed": average(recovered),
        "recovery_observed_rounds": average(row["recovery_observed_rounds"] for row in drifts),
        **detection,
        **costs,
        "post_replay_mean_age": average(row["post_replay_mean_age"] for row in drifts),
        "post_pre_drift_replay_fraction": average(row["post_pre_drift_replay_fraction"] for row in drifts),
        "reset_count": len(expected_resets),
    }
    if schedule:
        relative = aligned_reward_blocks(rewards, schedule, settings["plot_window"], 10000)
    else:
        relative = {}
    mechanism = (mechanism_series(arrays, schedule[0], detector.get("alarm"))
                 if schedule and "selector_entropy" in arrays else None)
    return row, drifts, costs, relative, mechanism


def mechanism_series(arrays, drift, alarm_settings):
    offset = np.arange(max(1, drift - 3000), min(len(arrays["reward"]), drift + 5000) + 1) - drift
    positions = drift + offset - 1
    entropy = arrays["selector_entropy"][positions]
    scores = arrays["detector_probability"][positions]
    replay = arrays.get("replay_rounds")
    age = []
    # Block averages avoid plotting a noisy replay sample mean every 16 rounds.
    if replay is not None:
        for start in range(0, len(offset), 125):
            current = positions[start:start + 125]
            values = replay[current]
            mask = values > 0
            if mask.any():
                age.append((float(offset[start:start + 125].mean()), float((current[:, None] + 1 - values)[mask].mean())))
    use_entropy = entropy[0] >= 0
    use_detector = scores[0] >= 0
    # Keep exact reset boundaries and sample the rest at a fixed stride.
    resets = arrays["reset_code"][positions]
    reset_effective = np.r_[False, resets[:-1] > 0]
    show = (offset % 25 == 0) | (offset == 0) | (resets > 0) | reset_effective
    alarm_mask = arrays["alarm"][positions]
    return {
        "entropy": list(zip(offset[show], entropy[show])) if use_entropy else [],
        "age": age,
        "score": list(zip(offset[show | alarm_mask], scores[show | alarm_mask])) if use_detector else [],
        "alarms": list(zip(offset[alarm_mask], scores[alarm_mask])),
        "resets": list(zip(offset[reset_effective], entropy[reset_effective])),
        "threshold": alarm_settings["threshold"] if use_detector else None,
    }


def validate_pairing(groups):
    for group in groups.values():
        if len(group["detectors"]) > 1:
            raise ValueError("Matched LSTM variants use different frozen detectors")
        for seed in {seed for _, seed in group["runs"]}:
            hashes = {row["record_order_sha256"] for (_, s), row in group["runs"].items() if s == seed}
            if len(hashes) != 1:
                raise ValueError(f"Algorithms at seed {seed} do not share a record order")


def add_run(group, root, config, run, drifts, costs):
    key = (run["algorithm"], run["seed"])
    if key in group["runs"]:
        raise ValueError(f"Duplicate run in the same benchmark: {key}")
    arrays = read_trace(root, run)
    summary, events, cost, relative, mechanism = evaluate(config, run, arrays)
    if summary["detector_sha256"]:
        group["detectors"].add(summary["detector_sha256"])
    group["runs"][key] = summary
    group["curves"][key] = relative
    if mechanism is not None:
        group["mechanisms"][key] = mechanism
    dims = group["dims"]
    drifts.extend({**dims, "algorithm": key[0], "seed": key[1], **event} for event in events)
    costs.append({**dims, **cost})


def collect(inputs, baselines=()):
    groups = {}
    drifts, costs = [], []
    training = {}
    for manifest in manifest_paths(inputs):
        saved = load_manifest(manifest)
        config = saved["config"]
        if "track5" not in config:
            raise ValueError(f"Expected a completed Track 5 manifest: {manifest}")
        detector = config["track5"]["detector"]
        if "sha256" in detector:
            training[detector["sha256"]] = detector["training"]
        protocol = {
            "reproduction": reproduction_protocol(config),
            "metrics": config["track5"]["metrics"],
            "replay_rng_stream_id": config["track5"]["replay"]["rng_stream_id"],
            "data_metadata": dataset_metadata(saved),
        }
        for run in saved["runs"]:
            dims = dimensions(config, run)
            group = groups.setdefault(tuple(dims.values()), {
                "dims": dims, "runs": {}, "curves": {}, "mechanisms": {}, "detectors": set(), "protocol": protocol,
                "track5": config["track5"],
                "plot_window": config["track5"]["metrics"]["plot_window"],
            })
            if group["protocol"] != protocol:
                raise ValueError("Matched runs disagree on data, algorithm or evaluation settings")
            add_run(group, manifest.parent, config, run, drifts, costs)
    if baselines:
        archives = {}
        for manifest in manifest_paths(baselines):
            saved = load_manifest(manifest)
            config = saved["config"]
            mode = config["environment"]["mode"]
            if ("track5" in config or mode in archives
                    or set(config["experiment"]["algorithms"]) != set(ALGORITHM_NAMES)):
                raise ValueError(f"Expected one original reproduction archive per environment: {manifest}")
            archives[mode] = (manifest.parent, saved)
        for group in groups.values():
            mode = group["dims"]["environment"]
            if mode not in archives:
                raise ValueError(f"No reproduction archive supplied for {mode}")
            root, saved = archives[mode]
            config = saved["config"]
            protocol = group["protocol"]
            if (protocol["reproduction"] != reproduction_protocol(config)
                    or protocol["data_metadata"] != dataset_metadata(saved)):
                raise ValueError(f"Reproduction configuration or prepared data does not match: {root}")
            seeds = {seed for _, seed in group["runs"]}
            if not seeds <= set(config["experiment"]["seeds"]):
                raise ValueError(f"Reproduction archive is missing paired seeds: {root}")
            for run in saved["runs"]:
                if run["seed"] not in seeds:
                    continue
                if (",".join(map(str, run["drift_rounds"])) != group["dims"]["schedule"]
                        or run["rounds"] != group["dims"]["rounds"]):
                    raise ValueError(f"Reproduction archive has different rounds or drift boundaries: {root}")
                add_run(group, root, {**config, "track5": group["track5"]}, run, drifts, costs)
    validate_pairing(groups)
    return groups, drifts, costs, training


def compare(group):
    rows, summaries = [], []
    runs = group["runs"]
    for treatment, reference in COMPARISONS:
        seeds = {seed for name, seed in runs if name == treatment} & {seed for name, seed in runs if name == reference}
        metric = "stationary_mean_reward" if not group["dims"]["schedule"] else "post_window_oracle_regret"
        deltas = []
        for seed in sorted(seeds):
            treated, control = runs[treatment, seed][metric], runs[reference, seed][metric]
            if treated is None or control is None:
                continue
            delta = treated - control
            rows.append({"treatment": treatment, "reference": reference, "seed": seed,
                         "metric": metric, "treated_value": treated, "reference_value": control, "delta": delta})
            deltas.append(delta)
        if deltas:
            summaries.append({"treatment": treatment, "reference": reference, "metric": metric,
                              **dispersion(deltas)})
    return rows, summaries


def summarize(groups):
    summaries, curves, pairs, pair_summaries = [], [], [], []
    for group in groups.values():
        dims = group["dims"]
        methods = sorted({name for name, _ in group["runs"]})
        for method in methods:
            selected = [row for (name, _), row in group["runs"].items() if method == name]
            for metric in METRICS:
                summaries.append({"algorithm": method, **dims, "metric": metric,
                                  **dispersion(row[metric] for row in selected)})
            by_offset = defaultdict(list)
            for (name, _), curve in group["curves"].items():
                if name == method:
                    for offset, value in curve.items():
                        by_offset[offset].append(value)
            curves.extend({**dims, "algorithm": method, "offset": offset, **dispersion(values)}
                          for offset, values in sorted(by_offset.items()))
        per_seed, pooled = compare(group)
        pairs.extend({**dims, **row} for row in per_seed)
        pair_summaries.extend({**dims, **row} for row in pooled)
    return summaries, curves, pairs, pair_summaries


def save_plots(destination, groups, curves, pairs):
    candidates = [group for group in groups.values() if group["dims"]["schedule"]]
    if not candidates:
        return
    group = max(candidates, key=lambda g: (len(g["runs"]), g["dims"]["rounds"]))
    dims = group["dims"]
    methods = (*NB2_MATRIX, *NB3_TRANSFER, "nb1", "linucb", "nb2_window_replay_reset")
    curves = [row for name in methods for row in curves
              if name == row["algorithm"] and all(row[key] == value for key, value in dims.items())]
    if not curves:
        return
    available = {row["algorithm"] for row in curves}
    families = [base for base in ("nb2", "nb3") if any(name.startswith(base) for name in available)]
    # A lone NB3 reference is already part of the summary and need not get its own figures.
    if families == ["nb2", "nb3"] and not any(name.startswith("nb3_") for name in available):
        families.remove("nb3")
    figures = {}
    for index, family in enumerate(families):
        prefix = f"{family}_" if index else ""
        selected = [row for row in curves if row["algorithm"].startswith(family)]
        seeds = [seed for name, seed in group["runs"] if name.startswith(family)]
        seed = min(seeds)
        show = ("", "_window_replay", "_decay_replay", "_lstm_replay_reset", "_oracle_reset")
        mechanism = {family + suffix: group["mechanisms"][family + suffix, seed] for suffix in show
                     if (family + suffix, seed) in group["mechanisms"]}
        matches = [row for row in pairs if row["treatment"].startswith(family)
                   and all(row[key] == value for key, value in dims.items())]
        figures[f"{prefix}drift_reward"] = track5_reward_figure(selected, group["plot_window"])
        if matches:
            figures[f"{prefix}paired_regret"] = track5_paired_figure(matches, dims["post_window"])
        if mechanism:
            figures[f"{prefix}mechanisms"] = track5_mechanism_figure(mechanism, seed)
    if not figures:
        figures["drift_reward"] = track5_reward_figure(curves, group["plot_window"])
    for name, figure in figures.items():
        figure.savefig(destination / f"{name}.png", dpi=160)
        figure.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True, help="Completed run folders or a parent")
    parser.add_argument("--baselines", nargs="+", type=Path, default=(), help="Original reproduction result folders")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = project_path(args.output_dir)
    if destination.exists():
        parser.error("Choose a new analysis output directory")
    groups, drifts, costs, training = collect(args.results, args.baselines)
    summaries, curves, pairs, pair_summaries = summarize(groups)
    per_seed = [{**group["dims"], **row} for group in groups.values() for row in group["runs"].values()]
    destination.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "per_seed": per_seed, "per_drift": drifts, "summary": summaries, "paired_per_seed": pairs,
        "paired_summary": pair_summaries, "aligned_reward": curves, "costs": costs,
    }.items():
        if rows:
            write_csv(destination / f"{name}.csv", rows)
    write_json(destination / "detector_offline_costs.json", training)
    save_plots(destination, groups, curves, pairs)
    print(f"Analyzed {len(per_seed)} completed runs in {len(groups)} cohort(s). Results: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

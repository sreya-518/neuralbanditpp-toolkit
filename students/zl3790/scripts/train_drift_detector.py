"""Fit and freeze a Track 5 detector using separate, whole Covertype trajectories."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from copy import deepcopy
import argparse
import faulthandler
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run_experiment import positive_int, nonnegative_int, project_path, write_json
from configs.abrupt_drift import CONFIG
from configs.track5 import OUTPUT_ROOT
from neuralbandit.evaluation.drift_metrics import alarm_matches
from neuralbandit.nonstationary.drift_detector import Alarm, DriftLSTM, feature_names, read_detector
from neuralbandit.runner import _atomic_write, iter_trace_chunks, load_checkpoint, load_prepared, run_one


def _change_points(spec):
    """Read periodic trajectories and the archived single-change format."""
    if "drift_rounds" in spec:
        return spec["drift_rounds"]
    drift = spec["drift_round"]
    return [] if drift is None else [drift]


def _response_targets(rounds, changes, response_rounds):
    targets = np.zeros(rounds, dtype=np.uint8)
    if changes != sorted(set(changes)):
        raise ValueError("Calibration change points must increase strictly")
    for drift in changes:
        if not 2 <= drift <= rounds - response_rounds + 1:
            raise ValueError("Calibration change point leaves a truncated response interval")
        targets[drift - 1:drift - 1 + response_rounds] = 1
    return targets


def _init_worker(config):
    global _trajectory_data
    faulthandler.enable()
    torch.set_num_threads(1)
    _trajectory_data = load_prepared(config)


def _generate(spec, config, directory, checkpoint_interval):
    """Save each trajectory as a resumable run instead of returning arrays over IPC."""
    current = deepcopy(config)
    changes = _change_points(spec)
    if not changes:
        current["environment"].update(mode="stationary", drift_interval=None)
        current["environment"].pop("drift_schedule", None)
    else:
        current["environment"].update(drift_interval=None, drift_schedule=changes)
    rounds = current["experiment"]["rounds"]
    checkpoint = directory / "checkpoint.pt"
    resume = checkpoint.is_file()
    label = f"Calibration {spec['split']} seed={spec['seed']}"
    if resume:
        completed = load_checkpoint(checkpoint)["environment"]["completed_rounds"]
        print(f"{label} resuming at round {completed:,}/{rounds:,}", flush=True)
    elif directory.is_dir():
        # An exit during the first atomic checkpoint can leave an uncommitted temporary file.
        entries = list(directory.iterdir())
        if any(not path.is_file() or path.suffix != ".tmp" for path in entries):
            raise ValueError(f"Calibration trajectory is missing its checkpoint: {directory}")
        for path in entries:
            path.unlink()
        directory.rmdir()

    def progress(point):
        completed = point["round"]
        if completed % 100_000 == 0 and completed < rounds:
            print(f"{label} round={completed:,}/{rounds:,}", flush=True)

    contexts, labels, metadata = _trajectory_data
    run_one(spec["policy"], config=current, seed=spec["seed"], contexts=contexts, labels=labels,
            data_metadata=metadata, on_checkpoint=progress, artifact_dir=directory,
            checkpoint_interval=checkpoint_interval, trace_chunk_size=checkpoint_interval, resume=resume)


def _generate_pending(config, args, plans):
    def pending():
        return [(spec, path) for spec, path in plans if not (path / "trace_index.json").is_file()]

    total = len(plans)
    remaining = pending()
    completed = total - len(remaining)
    if completed:
        print(f"Found {completed}/{total} completed calibration trajectories", flush=True)
    if not remaining:
        return
    interval = args.checkpoint_interval
    if args.jobs == 1:
        _init_worker(config)
        for spec, directory in remaining:
            _generate(spec, config, directory, interval)
            completed += 1
            print(f"Generated calibration trajectory {completed}/{total}", flush=True)
        return

    for attempt in range(3):
        try:
            with ProcessPoolExecutor(args.jobs, initializer=_init_worker, initargs=(config,)) as executor:
                futures = [executor.submit(_generate, spec, config, directory, interval)
                           for spec, directory in remaining]
                for future in as_completed(futures):
                    future.result()
                    completed += 1
                    print(f"Generated calibration trajectory {completed}/{total}", flush=True)
            return
        except BrokenProcessPool as error:
            remaining = pending()
            completed = total - len(remaining)
            if not remaining:
                return
            if attempt == 2:
                raise RuntimeError("Calibration workers repeatedly exited. Run the same command with --resume "
                                   "to continue from the saved checkpoints.") from error
            print(f"Calibration worker exited. Restarting the unfinished trajectories ({completed}/{total} saved).",
                  flush=True)


def _read_observations(directory, output):
    start = 0
    for trace in iter_trace_chunks(directory / "trace_index.json"):
        actions, rewards = trace["action"], trace["reward"]
        indices = np.arange(len(actions))
        predictions = trace["scores"][indices, actions]
        stop = start + len(actions)
        block = output[start:stop]
        block[:, :-3] = 0
        block[indices, actions] = 1
        block[:, -3] = predictions
        block[:, -2] = rewards
        block[:, -1] = rewards - predictions
        start = stop
    if start != len(output):
        raise ValueError(f"Incomplete calibration trajectory: {directory}")


def generate_trajectories(config, args, output):
    rounds = config["experiment"]["rounds"]
    earliest, latest = max(2, int(rounds * .3)), min(int(rounds * .7), rounds - args.response_rounds + 1)
    periodic = None
    if args.drift_interval is not None:
        periodic = list(range(args.drift_interval + 1, rounds + 1, args.drift_interval))
        if not periodic or args.response_rounds > args.drift_interval or periodic[-1] + args.response_rounds - 1 > rounds:
            raise ValueError("Periodic drifts must have at least one change and full, nonoverlapping response windows")
    elif earliest > latest:
        raise ValueError("Trajectory rounds must allow a full response window around a random change")
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 511]))
    specs = []
    for split_id, (split, count) in enumerate(
        zip(("train", "validation", "test"), (args.train_streams, args.validation_streams, args.test_streams))
    ):
        if not 2 <= count < 100_000:
            raise ValueError("Each split needs between 2 and 99,999 trajectories")
        for index in range(count):
            spec = {
                "split": split, "seed": 100_000 * (split_id + 1) + args.seed + index,
                "policy": args.policies[index % len(args.policies)],
            }
            if periodic is None:
                spec["drift_round"] = int(rng.integers(earliest, latest + 1)) if index % 3 else None
            else:
                spec["drift_rounds"] = periodic if index % 3 else []
            specs.append(spec)
    start = perf_counter()
    print(f"Generating {len(specs)} calibration trajectories, {rounds:,} rounds each", flush=True)
    plans = [(spec, output / "calibration" / f"{spec['split']}_seed_{spec['seed']}") for spec in specs]
    _generate_pending(config, args, plans)
    names = feature_names(config["data"]["n_actions"])
    inputs = np.empty((len(specs), rounds, len(names)), dtype=np.float32)
    targets = np.empty((len(specs), rounds), dtype=np.uint8)
    for index, (spec, directory) in enumerate(plans):
        _read_observations(directory, inputs[index])
        targets[index] = _response_targets(rounds, _change_points(spec), args.response_rounds)
    metadata = {
        "version": 1, "features": names,
        "normalization": "identity", "response_rounds": args.response_rounds,
        "rounds_per_stream": rounds, "trajectories": specs,
        "source_data": config["data"]["prepared_path"],
        "generation_seconds": perf_counter() - start,
        "behavior_policy_config": {key: config[key] for key in ("neural", "committee", "nb3")},
    }
    return inputs, targets, metadata


def read_trajectories(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        return data["observations"], data["targets"], metadata


def validate_trajectories(inputs, targets, metadata):
    specs = metadata["trajectories"]
    if metadata["version"] != 1 or metadata["normalization"] != "identity" or (
        inputs.shape != (len(specs), metadata["rounds_per_stream"], len(metadata["features"]))
        or targets.shape != inputs.shape[:2] or not np.isfinite(inputs).all()
    ):
        raise ValueError("Trajectory schema does not match the detector features")
    if len({spec["seed"] for spec in specs}) != len(specs):
        raise ValueError("Splits must consist of disjoint trajectory seeds")
    for row, spec in zip(targets, specs):
        expected = _response_targets(len(row), _change_points(spec), metadata["response_rounds"])
        if not np.array_equal(row, expected):
            raise ValueError("A labeled trajectory does not match its response interval")
    for split in ("train", "validation", "test"):
        changes = {bool(_change_points(spec)) for spec in specs if spec["split"] == split}
        if changes != {False, True}:
            raise ValueError(f"{split} must have both stationary and shifted trajectories")


@torch.inference_mode()
def sequence_logits(model, inputs, chunk_size):
    """Carry state across chunks without materializing all hidden activations."""
    result = torch.empty(inputs.shape[:2], dtype=inputs.dtype)
    state = None
    for start in range(0, inputs.shape[1], chunk_size):
        stop = start + chunk_size
        result[:, start:stop], state = model(inputs[:, start:stop], state)
    return result


def evaluate_alarms(probabilities, specs, settings, match_window):
    rows = []
    delays = []
    for sequence, spec in zip(probabilities, specs):
        alarm = Alarm(**settings)
        found = [t for t, score in enumerate(sequence, 1) if alarm.observe(t, float(score))]
        changes = _change_points(spec)
        matched, extras = alarm_matches(changes, found, len(sequence), match_window)
        event_delays = [alarm_round - drift for drift, alarm_round in matched.items()]
        delays.extend(event_delays)
        row = {**spec, "alarm_rounds": found, "hit": len(matched),
               "miss": len(changes) - len(matched), "extra_alarms": extras,
               "detection_delay": sum(event_delays) / len(event_delays) if event_delays else None}
        if "drift_rounds" in spec:
            row["matched_alarm_rounds"] = matched
        rows.append(row)
    hits, misses, extras = (sum(row[key] for row in rows) for key in ("hit", "miss", "extra_alarms"))
    stationary = [row for row in rows if not _change_points(row)]
    summary = {
        "hits": hits, "misses": misses, "extra_alarms": extras,
        "event_f1": 2 * hits / (2 * hits + misses + extras) if hits else 0.0,
        "mean_detection_delay": float(np.mean(delays)) if delays else None,
        "stationary_false_alarms_per_10000": (
            sum(row["extra_alarms"] for row in stationary) * 10000 / (len(stationary) * probabilities.shape[1])
        ),
    }
    return summary, rows


def fit_detector(inputs, targets, metadata, args, reference=None):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = DriftLSTM(inputs.shape[-1], args.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    specs = metadata["trajectories"]
    indices = {split: [i for i, spec in enumerate(specs) if spec["split"] == split]
               for split in ("train", "validation", "test")}
    inputs = torch.from_numpy(inputs.astype(np.float32, copy=False))
    targets = torch.from_numpy(targets.astype(np.float32))
    train_x, train_y = inputs[indices["train"]], targets[indices["train"]]
    val_x, val_y = inputs[indices["validation"]], targets[indices["validation"]]
    val_positive = val_y.bool()
    positives = train_y.sum()
    positive_weight = (train_y.numel() - positives) / positives
    best_state, best_loss, best_epoch = None, float("inf"), 0
    began = perf_counter()
    losses = []
    validation_scores = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        state = None
        for start in range(0, train_x.shape[1], args.sequence_chunk):
            stop = start + args.sequence_chunk
            optimizer.zero_grad(set_to_none=True)
            logits, state = model(train_x[:, start:stop], state)
            loss = F.binary_cross_entropy_with_logits(logits, train_y[:, start:stop], pos_weight=positive_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = tuple(value.detach() for value in state)
        model.eval()
        logits = sequence_logits(model, val_x, args.sequence_chunk)
        validation_loss = float(F.binary_cross_entropy_with_logits(logits, val_y, pos_weight=positive_weight))
        losses.append(validation_loss)
        scores = logits.sigmoid()
        drift_score = float(scores[val_positive].mean())
        other_score = float(scores[~val_positive].mean())
        validation_scores.append({"epoch": epoch, "drift_window_mean": drift_score,
                                  "outside_window_mean": other_score})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = deepcopy(model.state_dict())
        print(f"Detector epoch {epoch}/{args.epochs} validation_loss={validation_loss:.6f} "
              f"val_score_drift={drift_score:.6g} val_score_other={other_score:.6g}", flush=True)
    model.load_state_dict(best_state)
    fit_seconds = perf_counter() - began
    val_scores = sequence_logits(model, val_x, args.sequence_chunk).sigmoid().numpy()
    val_specs = [specs[i] for i in indices["validation"]]
    calibration = []
    for threshold in np.arange(.10, .91, .025):
        threshold = round(float(threshold), 3)
        settings = {
            "threshold": threshold, "consecutive": args.consecutive, "cooldown": args.cooldown,
            "rearm_below": max(0.0, threshold - args.rearm_margin), "rearm_rounds": args.rearm_rounds,
        }
        metrics, _ = evaluate_alarms(val_scores, val_specs, settings, args.alarm_match_window)
        calibration.append((settings, metrics))
    alarm, _ = max(calibration, key=lambda candidate: (
        candidate[1]["event_f1"], -candidate[1]["extra_alarms"], candidate[0]["threshold"],
    ))
    validation, val_rows = evaluate_alarms(val_scores, val_specs, alarm, args.alarm_match_window)
    test_inputs = inputs[indices["test"]]
    test_specs = [specs[i] for i in indices["test"]]
    test_scores = sequence_logits(model, test_inputs, args.sequence_chunk).sigmoid().numpy()
    test, test_rows = evaluate_alarms(test_scores, test_specs, alarm, args.alarm_match_window)
    training = {
        "policies": sorted({spec["policy"] for spec in specs}), "torch_seed": args.seed,
        "streams": {split: len(ids) for split, ids in indices.items()},
        "trajectory_rounds": metadata["rounds_per_stream"], "response_rounds": metadata["response_rounds"],
        "epochs": args.epochs, "best_epoch": best_epoch, "sequence_chunk": args.sequence_chunk,
        "learning_rate": 0.003, "positive_weight": float(positive_weight),
        "alarm_match_window": args.alarm_match_window,
        "fit_seconds": fit_seconds, "generation_seconds": metadata["generation_seconds"],
    }
    bundle = {
        "version": 1, "features": metadata["features"], "normalization": metadata["normalization"],
        "hidden_size": args.hidden_size, "model_state": best_state, "alarm": alarm, "training": training,
    }
    report = {
        "training": training, "alarm": alarm, "validation_loss_per_epoch": losses,
        "validation_scores_per_epoch": validation_scores,
        "validation": validation, "validation_trajectories": val_rows,
        "test": test, "test_trajectories": test_rows,
        "threshold_candidates": [{"threshold": settings["threshold"], **metrics}
                                 for settings, metrics in calibration],
    }
    if reference is not None:
        frozen, digest = reference
        if frozen["features"] != metadata["features"]:
            raise ValueError("Reference detector feature order differs from the calibration trajectories")
        old = DriftLSTM(test_inputs.shape[-1], frozen["hidden_size"]).eval()
        old.load_state_dict(frozen["model_state"])
        old_scores = sequence_logits(old, test_inputs, args.sequence_chunk).sigmoid().numpy()
        old_test, old_rows = evaluate_alarms(old_scores, test_specs, frozen["alarm"], args.alarm_match_window)
        report["reference_detector"] = {
            "sha256": digest, "alarm": frozen["alarm"], "test": old_test, "test_trajectories": old_rows,
        }
    return bundle, report


@contextmanager
def _lock_output(output):
    """Hold an OS file lock so two commands cannot write the same recovery files."""
    with (output / ".calibration.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another calibration command is using {output}") from error
        yield


def _train_in_output(config, args, source, output, reference=None):
    with source.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    settings = {
        "version": 1, "config": config, "source": str(source), "source_sha256": digest,
        "options": {key: value for key, value in vars(args).items()
                    if value is not None and key not in (
                        "output_dir", "data", "trajectories", "jobs", "resume", "reference_detector"
                    )},
        "uses_saved_trajectories": args.trajectories is not None,
    }
    if reference is not None:
        settings["reference_detector_sha256"] = reference[1]
    settings_path = output / "run_settings.json"
    if settings_path.is_file():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Calibration settings differ. Repeat the original options with --resume.")
    else:
        if any(path.name != ".calibration.lock" for path in output.iterdir()):
            raise ValueError("Choose a new output directory for calibration")
        write_json(settings_path, settings)

    weights = output / "detector.pt"
    training_report = output / "training_report.json"
    if weights.is_file() and training_report.is_file():
        saved = json.loads(training_report.read_text(encoding="utf-8"))
        if saved["detector_sha256"] != sha256(weights.read_bytes()).hexdigest():
            raise ValueError("Saved detector checksum differs from the training report")
        print(f"Detector already complete: {weights}", flush=True)
        return

    generated = output / "trajectories.npz"
    if args.trajectories is not None:
        inputs, targets, metadata = read_trajectories(source)
    elif generated.is_file():
        print("Loading saved calibration trajectories", flush=True)
        inputs, targets, metadata = read_trajectories(generated)
    else:
        inputs, targets, metadata = generate_trajectories(config, args, output)
    validate_trajectories(inputs, targets, metadata)
    if args.trajectories is None and not generated.is_file():
        _atomic_write(generated, lambda handle: np.savez_compressed(
            handle, observations=inputs, targets=targets, metadata=json.dumps(metadata)
        ))
    write_json(output / "trajectory_manifest.json", metadata)
    bundle, report = fit_detector(inputs, targets, metadata, args, reference)
    _atomic_write(weights, lambda handle: torch.save(bundle, handle))
    report["detector_sha256"] = sha256(weights.read_bytes()).hexdigest()
    write_json(training_report, report)
    print(f"Frozen detector saved to {weights}", flush=True)
    print(f"Held-out test: {report['test']}", flush=True)
    if reference is not None:
        print(f"Reference detector on the same held-out test: {report['reference_detector']['test']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_ROOT).with_name("detector_benchmark"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--trajectories", type=Path, help="Read a previously generated trajectories.npz")
    parser.add_argument("--reference-detector", type=Path,
                        help="Evaluate frozen reference weights and alarm settings on the same held-out trajectories")
    parser.add_argument("--policies", nargs="+", choices=("nb2", "nb3"), default=["nb2"])
    parser.add_argument("--rounds", type=positive_int, default=CONFIG["experiment"]["rounds"],
                        help="Rounds per independent calibration trajectory (defaults to the reproduction length)")
    parser.add_argument("--drift-interval", type=positive_int,
                        help="Use periodic changes on drift trajectories instead of a single random change")
    parser.add_argument("--train-streams", type=positive_int, default=12)
    parser.add_argument("--validation-streams", type=positive_int, default=6)
    parser.add_argument("--test-streams", type=positive_int, default=6)
    parser.add_argument("--response-rounds", type=positive_int, default=500)
    parser.add_argument("--alarm-match-window", type=positive_int, default=600)
    parser.add_argument("--hidden-size", type=positive_int, default=32)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--sequence-chunk", type=positive_int, default=250)
    parser.add_argument("--consecutive", type=positive_int, default=8)
    parser.add_argument("--cooldown", type=nonnegative_int, default=500)
    parser.add_argument("--rearm-rounds", type=positive_int, default=20)
    parser.add_argument("--rearm-margin", type=float, default=.07)
    parser.add_argument("--seed", type=nonnegative_int, default=511)
    parser.add_argument("--jobs", type=positive_int, default=4)
    parser.add_argument("--checkpoint-interval", type=positive_int, default=10000,
                        help="Save each unfinished calibration trajectory every N rounds (default: 10000)")
    parser.add_argument("--resume", action="store_true", help="Continue calibration in the same --output-dir")
    args = parser.parse_args()
    if not 0 < args.rearm_margin < 1:
        parser.error("--rearm-margin must be in (0, 1)")
    if args.trajectories is not None and args.drift_interval is not None:
        parser.error("--drift-interval sets the schedule for generated trajectories only")
    output = project_path(args.output_dir)
    config = deepcopy(CONFIG)
    config["data"]["prepared_path"] = str(project_path(args.data or config["data"]["prepared_path"]))
    config["experiment"]["rounds"] = args.rounds
    source = project_path(args.trajectories or config["data"]["prepared_path"])
    if not source.is_file():
        parser.error(f"Calibration source is missing: {source}")
    reference = None
    try:
        if args.reference_detector is not None:
            reference = read_detector(project_path(args.reference_detector))
        output.mkdir(parents=True, exist_ok=args.resume)
    except FileExistsError:
        parser.error("Choose a new detector output directory or use --resume")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        with _lock_output(output):
            _train_in_output(config, args, source, output, reference)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

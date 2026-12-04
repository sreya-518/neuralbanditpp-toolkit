"""Run configured benchmarks and save per-seed results and mean curves.

Examples (from the project root after installation):
    python -B scripts/run_experiment.py --config stationary --algorithms nb1 --rounds 1000
    python -B scripts/run_experiment.py --config abrupt_drift --rounds 2000 --drift-interval 500

Detailed traces and recovery checkpoints are enabled by default. To continue an
interrupted run, repeat the original command with the same output directory and
add --resume. Do not launch concurrent processes into the same output directory.
To run past the end of a completed experiment, pass --extend-from, a larger
--rounds value, and a separate --output-dir.

Track 5 inherits the selected reproduction configuration's stream, rounds,
seeds and evaluation protocol.

Importing this script does not start an experiment or write output files.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import importlib
from importlib.metadata import version
import json
import io
from pathlib import Path
import platform
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def project_path(value: str | Path) -> Path:
    """Resolve workspace paths consistently with the data preparation script."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def positive_int(value: str) -> int:
    """Parse a strictly positive command-line integer."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer")
    return parsed


def nonnegative_int(value: str) -> int:
    """Parse a seed value."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Seed must be nonnegative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    from neuralbandit.runner import SUPPORTED_ALGORITHMS
    parser = argparse.ArgumentParser(description="Run NeuralBandit and LinUCB benchmarks.")
    parser.add_argument("--config", choices=("stationary", "abrupt_drift", "track5"),
                        help="Benchmark configuration (default: stationary)")
    parser.add_argument("--algorithms", nargs="+", choices=SUPPORTED_ALGORITHMS)
    parser.add_argument("--rounds", type=positive_int, help="Override rounds per algorithm and seed.")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed-count", type=positive_int, help="Use the first N configured seeds.")
    seeds.add_argument("--seeds", nargs="+", type=nonnegative_int, help="Use these explicit seeds.")
    parser.add_argument("--drift-interval", type=positive_int, help="Override abrupt-drift interval.")
    parser.add_argument("--mode", choices=("stationary", "abrupt_drift"), help="Reproduction benchmark for Track 5.")
    parser.add_argument("--detector", type=Path, help="Frozen Track 5 detector artifact.")
    parser.add_argument("--window-size", type=positive_int, help="Replay window capacity.")
    parser.add_argument("--replay-frequency", type=positive_int, help="Run replay every N real interactions.")
    parser.add_argument("--replay-batch-size", type=positive_int, help="Records to replay per scheduled update.")
    parser.add_argument("--alpha", type=float, help="Weight before the last LSTM alarm.")
    parser.add_argument("--half-life", type=float, help="Fixed age-decay half-life in rounds.")
    parser.add_argument("--log-interval", type=positive_int, help="Override metric checkpoint interval.")
    parser.add_argument("--tail-window", type=positive_int, help="Override requested tail accuracy window.")
    parser.add_argument("--nb3-reward-rule", choices=("team_reward", "played_action_only"))
    parser.add_argument("--data", type=Path, help="Override prepared .npz path; no downloading.")
    parser.add_argument("--output-dir", type=Path, help="New results directory, or original directory with --resume.")
    parser.add_argument("--checkpoint-interval", type=positive_int,
                        help="Save recovery state every N rounds (default: 10000).")
    parser.add_argument("--trace-chunk-size", type=positive_int,
                        help="Buffer at most N rounds per trace block (default: 10000).")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from saved checkpoints; repeat the original experiment options.")
    parser.add_argument("--extend-from", type=Path,
                        help="Completed experiment to continue in a new directory to a larger --rounds total.")
    parser.add_argument("--progress-every", type=positive_int,
                        help="Print progress at the first metric point at or after every N rounds.")
    parser.add_argument("--quiet", action="store_true", help="Suppress checkpoint progress, not run summaries.")
    return parser


def prepare_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    """Import a Python configuration and apply overrides to a private copy."""
    if args.config == "track5":
        from configs.track5 import benchmark_config
        config = benchmark_config(args.mode or "abrupt_drift")
    else:
        if args.mode is not None:
            parser.error("--mode requires --config track5")
        config = deepcopy(importlib.import_module(f"configs.{args.config or 'stationary'}").CONFIG)
    experiment, evaluation = config["experiment"], config["evaluation"]
    if args.algorithms is not None:
        experiment["algorithms"] = args.algorithms.copy()
    if len(set(experiment["algorithms"])) != len(experiment["algorithms"]):
        parser.error("Algorithm names must not be repeated")
    if args.rounds is not None:
        experiment["rounds"] = args.rounds
    if args.seeds is not None:
        experiment["seeds"] = args.seeds.copy()
    elif args.seed_count is not None:
        if args.seed_count > len(experiment["seeds"]):
            parser.error("--seed-count exceeds configured seeds; use --seeds for explicit values")
        experiment["seeds"] = experiment["seeds"][:args.seed_count]
    if not experiment["seeds"] or len(set(experiment["seeds"])) != len(experiment["seeds"]):
        parser.error("Seeds must be nonempty and distinct")
    if args.drift_interval is not None:
        if config["environment"]["mode"] != "abrupt_drift":
            parser.error("--drift-interval requires an abrupt-drift environment")
        config["environment"]["drift_interval"] = args.drift_interval
    if args.log_interval is not None:
        evaluation["log_interval"] = args.log_interval
    if args.tail_window is not None:
        evaluation["tail_window"] = args.tail_window
    if args.nb3_reward_rule is not None:
        config["nb3"]["selector_reward_rule"] = args.nb3_reward_rule
    if args.data is not None:
        config["data"]["prepared_path"] = str(args.data)
    if args.output_dir is not None:
        experiment["output_dir"] = str(args.output_dir)
    config["data"]["prepared_path"] = str(project_path(config["data"]["prepared_path"]))
    experiment["output_dir"] = str(project_path(experiment["output_dir"]))
    from neuralbandit.nonstationary.variants import VARIANTS
    variants = {name: VARIANTS[name] for name in experiment["algorithms"] if name in VARIANTS}
    track5 = config.get("track5")
    overrides = {
        "window_size": args.window_size, "frequency": args.replay_frequency,
        "batch_size": args.replay_batch_size, "alpha": args.alpha, "half_life": args.half_life,
    }
    if track5 is None:
        if variants or args.detector or any(value is not None for value in overrides.values()):
            parser.error("Track 5 options and variants require --config track5")
        return config
    track5["replay"].update({key: value for key, value in overrides.items() if value is not None})
    track5["variants"] = {name: {"base": variant.base, "replay": variant.replay, "reset": variant.reset}
                         for name, variant in variants.items()}
    if any(variant.uses_detector for variant in variants.values()):
        if args.detector is None:
            parser.error("LSTM variants require --detector with the frozen weights")
        from neuralbandit.nonstationary.drift_detector import read_detector
        detector_path = project_path(args.detector)
        try:
            bundle, digest = read_detector(detector_path)
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load frozen detector: {error}")
        track5["detector"].update(
            path=str(detector_path), sha256=digest, features=bundle["features"],
            normalization=bundle["normalization"], hidden_size=bundle["hidden_size"], alarm=bundle["alarm"],
            training=bundle.get("training", {}),
        )
    return config


def prepare_continuation(args):
    """Use the source snapshot for a new continuation or reload a staged one."""
    from neuralbandit.continuation import read_completed_source

    if args.rounds is None or args.output_dir is None:
        raise ValueError("--extend-from requires a target --rounds and a new --output-dir")
    if any(getattr(args, option) is not None for option in (
        "config", "mode", "data", "detector", "drift_interval", "log_interval", "tail_window",
        "nb3_reward_rule", "window_size", "replay_frequency", "replay_batch_size", "alpha",
        "half_life", "seed_count", "checkpoint_interval", "trace_chunk_size",
    )):
        raise ValueError("--extend-from inherits settings. Use --algorithms or --seeds to select archived runs.")
    source, output = project_path(args.extend_from), project_path(args.output_dir)
    if source == output or source in output.parents:
        raise ValueError("The continuation output must be outside its source experiment directory")
    if output.exists() and args.resume:
        settings = json.loads((output / "run_settings.json").read_text(encoding="utf-8"))
        experiment = settings["config"]["experiment"]
        if (settings.get("continuation", {}).get("source") != str(source)
                or experiment["output_dir"] != str(output) or experiment["rounds"] != args.rounds
                or (args.algorithms is not None and args.algorithms != experiment["algorithms"])
                or (args.seeds is not None and args.seeds != experiment["seeds"])):
            raise ValueError("Resume settings differ from the staged continuation")
        return settings, None

    original, manifest = read_completed_source(source)
    settings = deepcopy(original)
    experiment = settings["config"]["experiment"]
    source_rounds = experiment["rounds"]
    if args.rounds <= source_rounds:
        raise ValueError(f"Target --rounds must exceed the source's {source_rounds:,} rounds")
    for key in ("algorithms", "seeds"):
        selection = getattr(args, key)
        if selection is not None:
            if len(set(selection)) != len(selection) or not set(selection) <= set(experiment[key]):
                raise ValueError(f"--{key} must select distinct entries from the source run")
            experiment[key] = selection.copy()
    experiment.update(rounds=args.rounds, output_dir=str(output))
    settings["continuation"] = {"source": str(source), "source_rounds": source_rounds}
    return settings, (source, original, manifest)


def write_text(path: Path, text: str, *, overwrite: bool = False) -> None:
    """Atomically save derived output, retaining an identical existing file.

    Changed existing files may be replaced only during an explicitly requested
    resume of the matching experiment. Checkpoints retain the trained state if
    saving a summary or curve is interrupted.
    """
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        if not overwrite:
            raise FileExistsError(f"Output file already exists: {path}")
    from neuralbandit.runner import _atomic_write
    encoded = text.encode("utf-8")
    _atomic_write(path, lambda handle: handle.write(encoded))


def write_json(path: Path, data: dict, *, overwrite: bool = False) -> None:
    """Save plain JSON atomically, refusing nonfinite values."""
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_text(path, text, overwrite=overwrite)


def write_csv(path: Path, rows: list[dict], *, overwrite: bool = False) -> None:
    """Serialize nonempty tables atomically, without storing per-round traces in CSV."""
    if not rows:
        raise ValueError("Cannot save an empty curve or summary table")
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, handle.getvalue(), overwrite=overwrite)


def retain_completed_result(path: Path, result: dict) -> dict:
    """Keep a previously saved run's timings after verifying its restored outcome."""
    if not path.is_file():
        return result
    with path.open(encoding="utf-8") as handle:
        saved = json.load(handle)
    for field in ("algorithm", "seed", "config", "rounds", "summary", "curve",
                  "record_order_sha256", "drift_rounds", "nb3_selector_reward_rule", "artifacts"):
        if saved.get(field) != result.get(field):
            raise ValueError(f"Existing completed result does not match restored state: {path} ({field})")
    for field in ("interaction_rounds", "replay_records", "optimizer_steps", "alarm_rounds", "reset_events"):
        if saved.get("track5", {}).get(field) != result.get("track5", {}).get(field):
            raise ValueError(f"Existing Track 5 result does not match restored state: {path} ({field})")
    return saved


def print_checkpoint(point: dict) -> None:
    """Report actual observations without implying a full tail window."""
    print(
        f"{point['environment_mode']} {point['algorithm']} seed={point['seed']} "
        f"round={point['round']:,}/{point['target_rounds']:,} "
        f"accuracy={point['cumulative_accuracy']:.4f} "
        f"reward={point['cumulative_reward']:,} oracle_regret={point['oracle_regret']:,} "
        f"tail_accuracy={point['tail_accuracy']:.4f} "
        f"tail_n={point['tail_window_actual']:,}",
        flush=True,
    )


def progress_reporter(config, interval):
    """Filter console updates independently of metric logging and recovery checkpoints."""
    mode = config["environment"]["mode"]
    target = config["experiment"]["rounds"]
    reported_blocks = {}

    def report(point):
        if interval is not None:
            key = (point["algorithm"], point["seed"])
            block = point["round"] // interval
            if point["round"] != target and block <= reported_blocks.get(key, 0):
                return
            reported_blocks[key] = block
        print_checkpoint({**point, "environment_mode": mode, "target_rounds": target})

    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    extension = None
    if args.extend_from is not None:
        try:
            settings, extension = prepare_continuation(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        config = settings["config"]
    else:
        config = prepare_config(args, parser)
        settings = {
            "format_version": 1, "config": config,
            "checkpoint_interval": args.checkpoint_interval or 10000,
            "trace_chunk_size": args.trace_chunk_size or 10000,
        }
    output = Path(config["experiment"]["output_dir"])
    if output.exists() and not args.resume:
        parser.error(f"Output directory already exists; choose a new --output-dir: {output}")
    resuming_output = args.resume and extension is None
    if resuming_output:
        if args.extend_from is None:
            settings_path = output / "run_settings.json"
            if not settings_path.is_file():
                parser.error("No resumable experiment settings found; legacy short-run folders cannot be resumed")
            with settings_path.open(encoding="utf-8") as handle:
                saved_settings = json.load(handle)
            if saved_settings != settings:
                parser.error("Resume settings differ; repeat the original config, overrides, and checkpoint/chunk options")
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            with manifest_path.open(encoding="utf-8") as handle:
                completed = json.load(handle)
            expected_runs = len(config["experiment"]["algorithms"]) * len(config["experiment"]["seeds"])
            if (completed.get("status") != "complete" or completed.get("config") != config
                    or completed.get("completed_runs") != expected_runs):
                parser.error("Existing manifest does not describe the requested completed experiment")
            print(f"Experiment already complete; no training started: {output}")
            return 0
    if not Path(config["data"]["prepared_path"]).is_file():
        parser.error("Prepared data file is missing; run scripts/prepare_data.py first")

    from neuralbandit.runner import iter_runs
    from neuralbandit.evaluation.metrics import aggregate_curves

    # Gather versions before creating results, so missing packages fail early.
    runtime = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }
    if extension is not None:
        from neuralbandit.continuation import stage_continuation
        source, original, manifest = extension
        try:
            stage_continuation(source, output, original, manifest, settings)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif not resuming_output:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "run_settings.json", settings)
    evaluation = config["evaluation"]
    if evaluation["save_config_snapshot"]:
        write_json(output / "config.json", config, overwrite=resuming_output)
    origins = {(origin["algorithm"], origin["seed"]): origin
               for origin in settings.get("continuation", {}).get("origins", [])}
    if args.extend_from is not None:
        experiment = config["experiment"]
        requested = {(name, seed) for name in experiment["algorithms"] for seed in experiment["seeds"]}
        if requested != set(origins) or any(
            not (output / "artifacts" / f"{name}_seed_{seed}" / "checkpoint.pt").is_file()
            for name, seed in requested
        ):
            parser.error("The continuation is missing one or more saved checkpoints")
    runs = []
    callback = None if args.quiet else progress_reporter(config, args.progress_every)
    for result in iter_runs(
        config=config, on_checkpoint=callback, artifact_dir=output / "artifacts",
        checkpoint_interval=settings["checkpoint_interval"], trace_chunk_size=settings["trace_chunk_size"],
        resume=resuming_output or extension is not None,
    ):
        name, seed = result["algorithm"], result["seed"]
        run_path = output / f"{name}_seed_{seed}.json"
        if (name, seed) in origins:
            origin = origins[name, seed]
            added = result["rounds"] - origin["rounds"]
            reward = result["summary"]["cumulative_reward"] - origin["cumulative_reward"]
            result["continuation"] = {
                "continued_from_round": origin["rounds"], "added_rounds": added,
                "added_reward": reward, "added_accuracy": reward / added,
                "added_loop_seconds": result["loop_seconds"] - origin["loop_seconds"],
            }
        if resuming_output:
            result = retain_completed_result(run_path, result)
        if evaluation["save_per_seed"]:
            # Preserve every completed run promptly if a later run fails.
            write_json(run_path, result, overwrite=resuming_output)
            write_csv(output / f"{name}_seed_{seed}.csv", result["curve"], overwrite=resuming_output)
        runs.append(result)
        summary = result["summary"]
        added_message = ""
        if "continuation" in result:
            added = result["continuation"]
            added_message = f", added_rounds={added['added_rounds']:,}, added_seconds={added['added_loop_seconds']:.2f}"
        print(
            f"Completed {name} seed={seed}: rounds={result['rounds']:,}, "
            f"accuracy={summary['cumulative_accuracy']:.4f}, "
            f"tail_accuracy={summary['tail_accuracy']:.4f} "
            f"(last {summary['tail_window_actual']:,} rounds), "
            f"throughput={result['rounds_per_second']:.1f} rounds/s{added_message}",
            flush=True,
        )
    if evaluation["save_mean_curve"]:
        for name in config["experiment"]["algorithms"]:
            mean = aggregate_curves([run["curve"] for run in runs if run["algorithm"] == name])
            write_csv(output / f"{name}_mean.csv", mean, overwrite=resuming_output)
    summary_rows = [
        {
            "algorithm": run["algorithm"], "seed": run["seed"],
            **run["summary"],
            "nb3_selector_reward_rule": run["nb3_selector_reward_rule"],
            "loop_seconds": run["loop_seconds"],
            "rounds_per_second": run["rounds_per_second"],
            "record_order_sha256": run["record_order_sha256"],
            **run.get("continuation", {}),
        }
        for run in runs
    ]
    write_csv(output / "summary.csv", summary_rows, overwrite=resuming_output)
    # A manifest is written only after every requested run and aggregation succeeds.
    write_json(output / "manifest.json", {
        "schema_version": 1,
        "status": "complete",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "config": config,
        "completed_runs": len(runs),
        "regret_reference": "oracle",
        "artifact_format": "chunked_trace_v2",
        "checkpoint_interval": settings["checkpoint_interval"],
        "trace_chunk_size": settings["trace_chunk_size"],
        **({"continuation": settings["continuation"]} if origins else {}),
        "data_metadata": runs[0]["data_metadata"],
        "runs": [{key: value for key, value in run.items()
                  if key not in ("curve", "config", "data_metadata")} for run in runs],
    })
    print(f"Results saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run Track 5 on the same two benchmarks as the original reproduction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from run_experiment import PROJECT_ROOT, positive_int, project_path
from configs.track5 import OUTPUT_ROOT, REPRODUCTION_CONFIGS, VARIANT_NAMES, benchmark_config
from neuralbandit.continuation import read_completed_source
from neuralbandit.nonstationary.variants import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="both", choices=("both", *REPRODUCTION_CONFIGS))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--detector", type=Path, help="Frozen detector weights for LSTM variants")
    parser.add_argument("--jobs", type=positive_int, default=2)
    parser.add_argument("--algorithms", nargs="+", choices=VARIANT_NAMES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend-from", type=Path, help="Root of the completed Track 5 runs")
    parser.add_argument("--rounds", type=positive_int, help="Larger total rounds for --extend-from")
    parser.add_argument("--check", action="store_true", help="Print the inherited benchmark settings and exit")
    parser.add_argument("--analyze", action="store_true", help="Compare with the saved reproduction runs")
    parser.add_argument("--analysis-output", type=Path, help="New directory for --analyze")
    args = parser.parse_args()
    if args.algorithms and len(set(args.algorithms)) != len(args.algorithms):
        parser.error("Choose distinct algorithms")
    if (args.extend_from is None) != (args.rounds is None):
        parser.error("Use --extend-from and --rounds together")
    if args.extend_from is not None and args.detector is not None:
        parser.error("--extend-from inherits the original frozen detector")

    source = project_path(args.extend_from) if args.extend_from is not None else None
    default_output = Path(OUTPUT_ROOT) if source is None else source.with_name(f"{source.name}_{args.rounds}")
    root = project_path(args.output_dir or default_output)
    if source is not None and (root == source or source in root.parents):
        parser.error("The continuation output must be outside the completed Track 5 directory")
    modes = tuple(REPRODUCTION_CONFIGS) if args.mode == "both" else (args.mode,)
    benchmarks = {}
    for mode in modes:
        config = benchmark_config(mode)
        algorithms = config["experiment"]["algorithms"]
        if args.algorithms:
            algorithms = [name for name in args.algorithms if name in algorithms]
        if algorithms:
            benchmarks[mode] = (config, algorithms)
    if not benchmarks:
        parser.error("The selected methods do not run in the selected benchmark")

    runner = [sys.executable, "-B", str(PROJECT_ROOT / "scripts/run_experiment.py")]

    def command_for(directory, options):
        command = [*runner, *options, "--output-dir", str(directory), "--progress-every", "10000"]
        if directory.exists():
            if not args.resume or not (directory / "run_settings.json").is_file():
                parser.error(f"Use --resume for a matching run or choose another output directory: {directory}")
            command.append("--resume")
        return command

    def continuation_options(directory):
        return ["--extend-from", str(directory), "--rounds", str(args.rounds)]

    source_configs = {}
    if source is not None:
        from analyze_track5 import reproduction_protocol
        for mode, (config, algorithms) in benchmarks.items():
            for seed in config["experiment"]["seeds"]:
                for name in algorithms:
                    directory = source / mode / f"{name}_s{seed}"
                    try:
                        settings, _ = read_completed_source(directory)
                    except (OSError, ValueError) as error:
                        parser.error(f"Cannot continue {directory}: {error}")
                    saved = settings["config"]
                    experiment = saved["experiment"]
                    if (saved["environment"]["mode"] != mode or experiment["algorithms"] != [name]
                            or experiment["seeds"] != [seed] or args.rounds <= experiment["rounds"]):
                        parser.error(f"Invalid source or total rounds for {directory}")
                    reference = source_configs.setdefault(mode, saved)
                    if reproduction_protocol(saved) != reproduction_protocol(reference):
                        parser.error(f"The {mode} source runs do not share a benchmark protocol")

    needs_detector = any(VARIANTS[name].uses_detector for _, algorithms in benchmarks.values() for name in algorithms)
    if args.check:
        for mode, (config, algorithms) in benchmarks.items():
            experiment = config["experiment"]
            previous = source_configs.get(mode, config)
            total = args.rounds or experiment["rounds"]
            interval = previous["environment"]["drift_interval"]
            changes = [] if interval is None else list(range(interval + 1, total + 1, interval))
            start = f", from={previous['experiment']['rounds']:,}" if source is not None else ""
            print(f"{mode}: rounds={total:,}{start}, seeds={experiment['seeds']}, "
                  f"drift_rounds={changes}, variants={len(algorithms)}")
            print("  " + ", ".join(algorithms))
        return 0

    if source is None and needs_detector:
        if not args.detector:
            parser.error("LSTM variants require --detector with the frozen weights")
        from neuralbandit.nonstationary.drift_detector import read_detector
        try:
            read_detector(project_path(args.detector))
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load frozen detector: {error}")

    archive_dirs, commands = [], []
    analysis = project_path(args.analysis_output) if args.analysis_output else root / "analysis"
    if args.analyze:
        from analyze_track5 import load_manifest, reproduction_protocol
        if analysis.exists():
            parser.error("Choose a new --analysis-output for --analyze")
        for mode, (config, _) in benchmarks.items():
            archive = project_path(REPRODUCTION_CONFIGS[mode]["experiment"]["output_dir"])
            if source is not None and (source / "baselines" / mode / "manifest.json").is_file():
                archive = source / "baselines" / mode
            try:
                saved = load_manifest(archive / "manifest.json")
            except (OSError, ValueError) as error:
                parser.error(f"Cannot open the {mode} reproduction archive: {error}")
            archive_protocol = reproduction_protocol(saved["config"])
            target_protocol = reproduction_protocol(source_configs.get(mode, config))
            if source is not None:
                target_protocol["rounds"] = args.rounds
            archive_rounds = archive_protocol["rounds"]
            if source is not None and archive_rounds < args.rounds:
                archive_protocol["rounds"] = args.rounds
            if (archive_protocol != target_protocol
                    or saved["config"]["experiment"]["seeds"] != config["experiment"]["seeds"]):
                parser.error(f"The {mode} reproduction archive does not match the benchmark configuration")
            if source is not None and archive_rounds < args.rounds:
                try:
                    read_completed_source(archive)
                except (OSError, ValueError) as error:
                    parser.error(f"Cannot extend the {mode} baseline: {error}")
                destination = root / "baselines" / mode
                commands.append(command_for(destination, continuation_options(archive)))
                archive = destination
            archive_dirs.append(str(archive))

    for mode, (config, algorithms) in benchmarks.items():
        for seed in config["experiment"]["seeds"]:
            for name in algorithms:
                directory = root / mode / f"{name}_s{seed}"
                if source is not None:
                    options = continuation_options(source / mode / f"{name}_s{seed}")
                else:
                    options = ["--config", "track5", "--mode", mode, "--seeds", str(seed), "--algorithms", name]
                    if VARIANTS[name].uses_detector:
                        options.extend(("--detector", str(project_path(args.detector))))
                commands.append(command_for(directory, options))

    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(command):
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        list(executor.map(run, commands))
    if args.analyze:
        env["MPLCONFIGDIR"] = str(root / ".matplotlib_cache")
        run([sys.executable, "-B", str(PROJECT_ROOT / "scripts/analyze_track5.py"),
             "--results", *(str(root / mode) for mode in benchmarks), "--baselines", *archive_dirs,
             "--output-dir", str(analysis)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

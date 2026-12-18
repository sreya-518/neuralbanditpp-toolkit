"""Run matched Covertype bandit streams, using cached Qwen scores."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import numpy as np


def read_rows(path):
    rows = np.fromfile(path, dtype=np.uint8).reshape(-1, 14)
    if len(rows) == 0:
        raise ValueError("Prepare a nonempty Covertype binary first.")
    return rows


def cache_for(path, data):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (digest TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS scores (row_id INTEGER PRIMARY KEY, scores BLOB)")
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    saved = connection.execute("SELECT digest FROM metadata").fetchone()
    if saved is None:
        connection.execute("INSERT INTO metadata VALUES (?)", (digest,))
        connection.commit()
    elif saved[0] != digest:
        connection.close()
        raise ValueError("Cache belongs to a different prepared dataset. Use a separate cache path.")
    return connection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument("--drift-interval", type=int, default=0,
                        help="Rotate the rewarded class after this many rounds; 0 disables drift")
    parser.add_argument("--ucb-c", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use positive rounds and distinct nonnegative seeds.")
    if args.drift_interval < 0:
        parser.error("--drift-interval must be nonnegative.")
    rows = read_rows(args.data)
    methods = ["NB2", "NB2-UCB"]
    plans = []
    for seed in args.seeds:
        start = int(np.random.default_rng(seed).integers(len(rows)))
        plans.append((seed, start))
    priors = {}
    if not args.baselines_only:
        if args.cache is None or not args.cache.is_file():
            parser.error("Run score.py first and supply --cache, or use --baselines-only.")
        from contextlib import closing

        with closing(cache_for(args.cache, rows)) as db:
            priors = dict(db.execute("SELECT row_id, scores FROM scores"))
        for _, start in plans:
            needed = {(start + offset) % len(rows) for offset in range(min(args.rounds, len(rows)))}
            missing = needed.difference(priors)
            if missing:
                parser.error(f"Cache lacks {len(missing)} rows for start {start}. Complete score.py first.")
        methods += ["LLM-NB2", "LLM-NB2-UCB", "LLM-only"]

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    phases = []
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(directory) / ("bandits.exe" if os.name == "nt" else "bandits")
        source = Path(__file__).with_name("bandits.cpp")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        str(source), "-o", str(exe)], check=True)
        for seed, start in plans:
            score_file = Path(directory) / "scores.bin"
            if priors:
                with score_file.open("wb") as stream:
                    for offset in range(args.rounds):
                        stream.write(priors[(start + offset) % len(rows)])
            for method in methods:
                log = args.output / f"{method}_{seed}.csv"
                subprocess.run([str(exe), str(args.data), str(score_file), method,
                                str(seed), str(args.rounds), str(start),
                                str(args.ucb_c), str(log), str(args.drift_interval)], check=True)
                rewards = np.loadtxt(log, delimiter=",", skiprows=1, usecols=3, ndmin=1)
                results.append((method, seed, start, len(rewards), rewards.mean(),
                                rewards[:1000].mean(), rewards[-1000:].mean(),
                                rewards[-100000:].mean()))
                if args.drift_interval:
                    width = args.drift_interval
                    for phase, left in enumerate(range(0, len(rewards), width)):
                        window = rewards[left:left + width]
                        phases.append((method, seed, phase, left + 1, left + len(window),
                                       window.mean(), window[:1000].mean(), window[-1000:].mean()))
                print(f"{method:12s} seed={seed} reward={rewards.mean():.2%}", flush=True)
    with (args.output / "runs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "seed", "start", "rounds", "overall", "first_1000", "last_1000", "last_100000", "drift_interval"])
        writer.writerows((*row, args.drift_interval) for row in results)
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "mean_accuracy", "min_accuracy", "max_accuracy",
                         "mean_first_1000", "mean_last_1000", "mean_last_100000"])
        for method in methods:
            values = np.array([row[4:] for row in results if row[0] == method])
            writer.writerow([method, values[:, 0].mean(), values[:, 0].min(),
                             values[:, 0].max(), values[:, 1].mean(), values[:, 2].mean(),
                             values[:, 3].mean()])

    if phases:
        with (args.output / "drift_phases.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "seed", "phase", "start_round", "end_round",
                             "mean_reward", "first_1000", "last_1000"])
            writer.writerows(phases)


if __name__ == "__main__":
    main()

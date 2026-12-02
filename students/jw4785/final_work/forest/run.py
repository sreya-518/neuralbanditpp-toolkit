"""Build the C++17 learner and replay the predeclared Forest streams."""
import argparse
import csv
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent


def archive_path():
    for parent in HERE.parents:
        for relative in (
            "02_Stage2_Baselines/data/forest_prepared.npz",
            "original/NeuralBandit_Final_Project/02_Stage2_Baselines/data/forest_prepared.npz",
            "NeuralBandit_Final_Project/02_Stage2_Baselines/data/forest_prepared.npz",
        ):
            candidate = parent / relative
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("Pass --data PATH pointing to forest_prepared.npz.")


def write_sparse_train(archive, path):
    # Only the already shuffled training partition is loaded.
    with np.load(archive, allow_pickle=False) as data:
        x, y = data["X_train"], data["y_train"]
    if (x.shape != (len(y), 94) or not np.all((x == 0) | (x == 1))
            or np.any(y > 6) or np.any(y < 0)):
        raise ValueError("Invalid training data")
    payload = bytearray()
    for label, row in zip(y, x):
        active = np.flatnonzero(row).astype("uint8").tobytes()
        payload.extend((int(label), len(active)))
        payload.extend(active)
    path.write_bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    config = json.loads((HERE / "protocol.json").read_text())
    conditions = list(product(config["algorithms"], config["seeds"], config["streams"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        binary = root / "forest"
        stream = root / "train.bin"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", str(HERE / "forest.cpp"), "-o", str(binary)], check=True)
        checks = subprocess.check_output([str(binary), "--self-test"], text=True)
        (args.out / "checks.txt").write_text(checks)
        print(checks, flush=True)
        write_sparse_train(args.data or archive_path(), stream)

        def simulate(condition):
            method, seed, regime = condition
            grid = config["committee"] if method in {"NB2", "NB3"} else [config["nb1"]]
            params = [str(value) for pair in grid for value in pair]
            cmd = [str(binary), str(stream), method, str(seed), str(config["rounds"]), str(config["drift_interval"]),
                   str(config["window"]), regime, str(config["action_epsilon"]), str(config["model_gamma"]), *params]
            output = subprocess.check_output(cmd, text=True)
            values = [dict(algorithm=method, seed=seed, stream=regime, **row)
                      for row in csv.DictReader(io.StringIO(output))]
            print(f"{method}, seed {seed}, {regime}: complete", flush=True)
            return values

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            runs = list(pool.map(simulate, conditions))
    rows = [row for run in runs for row in run]
    with (args.out / "curves.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from summarize import summarize
    summarize(args.out)


if __name__ == "__main__":
    main()

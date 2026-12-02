"""Summarise the window logs of one protocol.

    python study/analyze.py study/forest/protocol.json
    python study/analyze.py study/routing/protocol.json

Writes, next to the protocol, results/by_run.csv (one row per run),
results/summary.csv (mean and sample SD over seeds) and results/paired.csv
(seed-paired differences between the tracking committee and each comparator,
with t intervals). Shifts occur at multiples of protocol["interval"].
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import stats


def read_run(path):
    with gzip.open(path, "rt") as file:
        header = file.readline().strip().split(",")
        table = np.loadtxt(file, delimiter=",", ndmin=2)
    return header, table


def load(protocol_path):
    protocol = json.loads(protocol_path.read_text())
    runs = {}
    for path in sorted((protocol_path.parent / "runs").glob("*.csv.gz")):
        method, condition, seed = path.name[:-7].split("__")
        if method in protocol["methods"] and condition in protocol["conditions"]:
            runs[(method, condition, int(seed[1:]))] = read_run(path)
    return protocol, runs


def metrics(protocol, condition, header, table):
    window, interval, rounds = protocol["window"], protocol["interval"], protocol["rounds"]
    rate = table[:, 1] / table[:, 2]
    tail = max(1, round(protocol.get("tail_rounds", rounds // 15) / window))
    per = interval // window
    out = {"overall": rate.mean(), "final": rate[-tail:].mean()}
    shifted = protocol["conditions"][condition]["shift"] != "none"
    for phase in range(rounds // interval):
        out[f"phase{phase + 1}"] = rate[phase * per:(phase + 1) * per].mean()
    if shifted:
        after, recover = [], []
        horizon = max(1, per // 5)                      # first fifth of a phase after each shift
        for shift in range(per, len(rate), per):
            before = rate[shift - max(1, per // 10):shift].mean()
            post = rate[shift:shift + per]
            after.append(post[:horizon].mean())
            reached = np.flatnonzero(post >= before - 0.02)
            recover.append((reached[0] + 1 if len(reached) else per) * window)
        out["after_shift"] = float(np.mean(after))
        out["recovery_rounds"] = float(np.mean(recover))
    for i, name in enumerate(c for c in header if c.startswith("aux")):
        out[name] = table[:, 3 + i].sum() / table[:, 2].sum()
    return out


def paired(values_a, values_b):
    diff = np.asarray(values_a) - np.asarray(values_b)
    n = len(diff)
    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return diff.mean(), diff.mean() - half, diff.mean() + half, n


def write(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--target", default="Tracking")
    args = parser.parse_args()
    protocol, runs = load(args.protocol)
    results = args.protocol.resolve().parent / "results"
    results.mkdir(exist_ok=True)
    by_run = []
    for (method, condition, seed), (header, table) in runs.items():
        row = {"method": method, "condition": condition, "seed": seed}
        row.update(metrics(protocol, condition, header, table))
        if "reference_accuracy" in protocol:
            row["regret"] = protocol["reference_accuracy"] * protocol["rounds"] - table[:, 1].sum()
        by_run.append(row)
    if args.target == "Tracking":
        write(results / "by_run.csv", by_run)
    keys = [k for k in by_run[0] if k not in ("method", "condition", "seed")]
    keys += [k for row in by_run for k in row if k not in keys and k not in ("method", "condition", "seed")]
    keys = list(dict.fromkeys(keys))
    summary, contrasts = [], []
    for method in protocol["methods"]:
        for condition in protocol["conditions"]:
            rows = [r for r in by_run if r["method"] == method and r["condition"] == condition]
            if not rows:
                continue
            line = {"method": method, "condition": condition, "seeds": len(rows)}
            for key in keys:
                values = [r[key] for r in rows if key in r]
                if values:
                    line[key] = np.mean(values)
                    line[key + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""
            summary.append(line)
            if method == args.target:
                continue
            target = {r["seed"]: r for r in by_run if r["method"] == args.target and r["condition"] == condition}
            common = sorted(set(target) & {r["seed"] for r in rows})
            mine = {r["seed"]: r for r in rows}
            for key in keys:
                if common and all(key in target[s] and key in mine[s] for s in common):
                    mean, low, high, n = paired([target[s][key] for s in common], [mine[s][key] for s in common])
                    contrasts.append({"target": args.target, "comparator": method, "condition": condition,
                                      "metric": key, "difference": mean, "ci_low": low, "ci_high": high, "seeds": n})
    if args.target == "Tracking":
        write(results / "summary.csv", summary)
    write(results / ("paired.csv" if args.target == "Tracking" else f"paired_{args.target}.csv"), contrasts)
    print(f"{len(by_run)} runs summarised in {results}")


if __name__ == "__main__":
    main()

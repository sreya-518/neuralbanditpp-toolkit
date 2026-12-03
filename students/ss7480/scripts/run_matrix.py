"""run the results matrix in parallel: python scripts/run_matrix.py [n_workers] [streams]

streams is a comma list (e.g. r1,r2) to run only those and merge them into the existing results.

writes results/summary.csv (one row per run) and results/curves.npz (window accuracy, sampled).
covertype is downloaded and encoded once into data/.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

## one numpy thread per worker, the pool is the parallelism
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd

from nbpp.algorithms import REGISTRY
from nbpp.evaluation import metrics, streams
from nbpp.evaluation.runner import run

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]
EVERY = 2000  # curve sampling step

## table rows: label -> (policy key, args)
VARIANTS = {
    "linucb": ("linucb", {}),
    "nb3": ("nb3", {}),
    "nb3 +discount .9999": ("nb3", {"rho": 0.9999}),
    "nb3 +discount .999": ("nb3", {"rho": 0.999}),
    "nb3 +reset": ("nb3", {"reset": True}),
    "nb3 +discount .999 +reset": ("nb3", {"rho": 0.999, "reset": True}),
    "nb3 literal 1/P update": ("nb3", {"importance_weighted": True}),
}
## detector sensitivity: the reset row at other page-hinkley thresholds (50 is the default above).
## looked up by `one`, run by scripts/run_extra.py, never part of the main table
PH_THRESHOLDS = [25, 100, 200, 400]
SWEEP = {f"nb3 +reset thr {h}": ("nb3", {"reset": True, "ph_threshold": float(h)}) for h in PH_THRESHOLDS}
## the rest of the original paper's family, run by scripts/run_extra.py repro.
## nb2 goes into the main table on every stream; nb1 is one row per committee member, stationary only
REPRO = {"nb2": ("nb2", {})}
NB1 = {f"nb1 h{h} lr{l:g}": ("nb1", {"hidden": h, "lr": l}) for h in (1, 5, 25, 50, 100) for l in (0.01, 0.1, 1.0)}
## the best single network of that grid on the stationary stream. it also goes on every drifting
## stream (scripts/run_extra.py single), to see what the committee is worth when the labels move
SINGLE = "nb1 h100 lr1"
## what the reset is made of, run by scripts/run_extra.py ablate on r0 and r3: the exp3 weights
## alone, the network re-initialization alone, and the reset with the milder discount (the main
## table only combines the reset with rho = .999)
ABLATE = {
    "nb3 +reset, weights only": ("nb3", {"reset": True, "reinit_frac": 0.0}),
    "nb3 +reset, re-init only": ("nb3", {"reset": True, "reset_weights": False}),
    "nb3 +discount .9999 +reset": ("nb3", {"rho": 0.9999, "reset": True}),
}
ABLATE_STREAMS = ["r0", "r3"]
## stream label -> (regime, stream args, rounds)
STREAMS = {
    "stationary": ("r0", {"period": 10**9}, 1_000_000),
    "r0": ("r0", {}, 1_500_000),
    # classes 1 and 2 (0-indexed) = 55% of rows: lodgepole pine <-> ponderosa pine
    "r3": ("r3", {"pair": [1, 2]}, 1_500_000),
    # r0 with 10% of rewards flipped
    "r1": ("r1", {}, 1_500_000),
    # r0 with each relabelling phased in over 100k rounds
    "r2": ("r2", {}, 1_500_000),
}


def data():
    d = ROOT / "data"
    if not (d / "bins94.npy").exists():
        X, y = streams.load_covertype(str(d))
        np.save(d / "bins94.npy", streams.encode_bins94(X))
        np.save(d / "y.npy", y)
    return np.load(d / "bins94.npy"), np.load(d / "y.npy")


def one(job):
    variant, stream_name, seed = job
    key, args = {**VARIANTS, **SWEEP, **REPRO, **NB1, **ABLATE}[variant]
    regime, sargs, rounds = STREAMS[stream_name]
    X, y = data()
    stream = streams.Stream(X, y, regime=regime, seed=seed, **sargs)
    policy = REGISTRY[key](stream.n_features, stream.n_actions, seed=seed, **args)
    out = run(policy, stream, rounds)
    c, drifts = out["correct"], out["drift_times"]
    # a recovery that never happens is counted as the full gap to the next drift
    adapt = [min(metrics.adaptation_time(c, td), stream.period) for td in drifts]
    alarms = getattr(policy, "alarms", [])
    row = {
        "variant": variant, "stream": stream_name, "seed": seed, "rounds": rounds,
        "acc_last_100k": metrics.stationary_accuracy(c),
        "acc_overall": float(c.mean()),
        "post_drift_regret_area": metrics.post_drift_regret_area(c, drifts),
        "adaptation_time": float(np.mean(adapt)) if adapt else np.nan,
        "not_recovered": int(sum(a >= stream.period for a in adapt)),
        "alarms": len(alarms),
        "false_alarms": int(sum(not any(0 <= t - td < 50_000 + stream.ramp for td in drifts) for t in alarms)),
        "us_per_round": out["seconds_per_round"] * 1e6,
        "nets_evaluated": out["nets_evaluated"], "nets_updated": out["nets_updated"], "params": out["params"],
    }
    return row, metrics.window_accuracy(c)[EVERY - 1::EVERY].astype(np.float32)


def main(workers, only=None):
    data()
    jobs = [(v, s, seed) for s in (only or STREAMS) for v in VARIANTS for seed in SEEDS
            if v != "nb3 literal 1/P update" or s == "stationary"]
    rows, curves = [], {}
    if only and (ROOT / "results/summary.csv").exists():
        # keep every stream that is not being re-run
        old = pd.read_csv(ROOT / "results/summary.csv")
        rows = old[~old.stream.isin(only)].to_dict("records")
        with np.load(ROOT / "results/curves.npz") as z:
            curves = {k: z[k] for k in z.files if k.split("|")[1] not in only}
    done0 = len(rows)
    with Pool(workers) as pool:
        for row, curve in pool.imap_unordered(one, jobs):
            rows.append(row)
            curves[f"{row['variant']}|{row['stream']}|{row['seed']}"] = curve
            print(f"[{len(rows) - done0}/{len(jobs)}] {row['stream']:10s} {row['variant']:28s} seed {row['seed']} "
                  f"acc {row['acc_last_100k']:.3f} area {row['post_drift_regret_area']:.0f}", flush=True)
            pd.DataFrame(rows).sort_values(["stream", "variant", "seed"]).to_csv(ROOT / "results/summary.csv", index=False)
            np.savez_compressed(ROOT / "results/curves.npz", **curves)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, sys.argv[2].split(",") if len(sys.argv) > 2 else None)

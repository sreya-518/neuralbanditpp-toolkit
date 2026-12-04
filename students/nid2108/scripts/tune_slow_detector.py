"""Gradual-drift iteration: tune a second, slow Page-Hinkley detector that runs next to the fast one.

VALIDATION seeds 100-104 only. The fast detector stays fixed (delta 0.2, lambda 10). Records NB2's residuals on
the gradual stream (cycle drift phased in over 100k steps), reuses the stationary and abrupt recordings from
tune_detector.py, and scans (delta_s, lambda_s) offline with the dual detector (either alarm restarts both).

Screening rule (fixed before looking at results): zero false alarms on the stationary, abrupt and gradual
runs, and no missed gradual drift (an alarm within transition + 100k steps of the drift start). The passing
settings are then compared by running the full method on the validation streams (cost of drift decides).

Usage:  python scripts/tune_slow_detector.py [--workers 10]
Outputs: results/raw/tune_detector/gradual_seed*.npz, results/summary/slow_detector_tuning.{md,json}
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nbandit import StreamConfig, load_covtype, make_stream
from nbandit.algos import run_algorithm
from nbandit.detectors import page_hinkley_dual, score_alarms

from tune_detector import COOLDOWN, OUT, RAW, T, VAL_SEEDS, WARMUP, record

FAST = (0.2, 10.0)
TRANSITION = 100_000
DELTAS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
LAMBDAS = [20, 50, 100, 200, 500, 1000, 2000, 5000]


def record_gradual(seed):
    path = RAW / f"gradual_seed{seed}.npz"
    if path.exists():
        return str(path)
    data = load_covtype()
    stream = make_stream(data, StreamConfig(T=T, seed=seed, drift_every=500_000, transition=TRANSITION))
    res = run_algorithm("nb2", data, stream, seed=seed, gamma=0.005, gamma_model=0.1,
                        relearn_at="detector", log_residual=True)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, residual=res["residual"], drift_points=stream.drift_points, rewards=res["rewards"])
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(record_gradual, VAL_SEEDS))
        list(ex.map(record, *zip(*itertools.product(["stationary", "nonstationary"], VAL_SEEDS))))
    envs = {"stationary": "stationary", "abrupt": "nonstationary", "gradual": "gradual"}
    runs = {(e, s): dict(np.load(RAW / f"{f}_seed{s}.npz")) for e, f in envs.items() for s in VAL_SEEDS}

    rows = []
    for ds, ls in itertools.product(DELTAS, LAMBDAS):
        r = {"delta_s": ds, "lambda_s": ls}
        for env in envs:
            fa, missed, delays, slow = 0, 0, [], 0
            for s in VAL_SEEDS:
                run = runs[(env, s)]
                al, which = page_hinkley_dual(run["residual"], *FAST, ds, float(ls), WARMUP, COOLDOWN)
                win = 100_000 + (TRANSITION if env == "gradual" else 0)
                sc = score_alarms(al, run["drift_points"].tolist(), T, match_window=win)
                fa += sc["false_alarms"]
                missed += sc["missed"]
                delays += [d for d in sc["delays"] if d is not None]
                slow += int((which == 1).sum())
            r[env] = {"false_alarms": fa, "missed": missed, "slow_alarms": slow,
                      "mean_delay": float(np.mean(delays)) if delays else None}
        rows.append(r)

    ok = [r for r in rows if all(r[e]["false_alarms"] == 0 for e in envs) and r["gradual"]["missed"] == 0]
    md = ["# Slow detector tuning (validation seeds 100-104; dual Page-Hinkley on NB2 residuals)", "",
          f"Fast detector fixed at delta = {FAST[0]}, lambda = {FAST[1]:g}. Gradual drift = cycle relabeling phased "
          f"in over {TRANSITION:,} steps; a gradual drift counts as detected by an alarm within "
          f"{TRANSITION + 100_000:,} steps of its start. Abrupt false alarms use NB2's residuals (no resets), "
          "so they are an approximation of the full method.", "",
          "Screening rule (fixed in advance): zero false alarms on stationary, abrupt and gradual runs, and no "
          "missed gradual drift.", "",
          f"{len(ok)} of {len(rows)} settings pass: " + (", ".join(f"({r['delta_s']}, {r['lambda_s']})" for r in ok) or "none"), "",
          "| delta_s | lambda_s | stationary FA | abrupt FA | abrupt missed | gradual FA | gradual missed | "
          "gradual mean delay | slow-detector alarms (gradual) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r["gradual"]
        d = "n/a" if g["mean_delay"] is None else f"{g['mean_delay']:,.0f}"
        md.append(f"| {r['delta_s']} | {r['lambda_s']} | {r['stationary']['false_alarms']} | "
                  f"{r['abrupt']['false_alarms']} | {r['abrupt']['missed']} | {g['false_alarms']} | {g['missed']} | "
                  f"{d} | {g['slow_alarms']} |")
    (OUT / "slow_detector_tuning.md").write_text("\n".join(md) + "\n")
    (OUT / "slow_detector_tuning.json").write_text(json.dumps({"fast": FAST, "passing": ok, "grid": rows}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()

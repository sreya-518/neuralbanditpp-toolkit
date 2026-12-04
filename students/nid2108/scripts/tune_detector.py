"""Tune the Page-Hinkley drift detector on VALIDATION seeds only (never the test seeds 0-9).

1. Record NB2's per-step prediction residuals (detect-only mode, which leaves NB2's behavior unchanged) on the
   stationary and the non-stationary stream, validation seeds 100-104.
2. Scan a grid of (delta, lambda) offline with the same Page-Hinkley code the kernel uses.
3. Selection rule (fixed before looking at results): among settings with zero false alarms on the stationary
   runs, no missed drifts and zero false alarms on the non-stationary runs, pick the smallest mean detection
   delay; ties go to the larger lambda (more conservative).

Usage:  python scripts/tune_detector.py [--workers 10]
Outputs: results/raw/tune_detector/*.npz (residuals), results/summary/detector_tuning.{md,json}
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nbandit import StreamConfig, load_covtype, make_stream
from nbandit.algos import run_algorithm
from nbandit.data import PROJECT_ROOT
from nbandit.detectors import page_hinkley, score_alarms

VAL_SEEDS = [100, 101, 102, 103, 104]
T = 2_500_000
ENVS = {"stationary": None, "nonstationary": 500_000}
RAW = PROJECT_ROOT / "results" / "raw" / "tune_detector"
OUT = PROJECT_ROOT / "results" / "summary"
DELTAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
LAMBDAS = [5, 10, 20, 50, 100, 200, 500, 1000]
WARMUP = COOLDOWN = 50_000


def record(env, seed):
    path = RAW / f"{env}_seed{seed}.npz"
    if path.exists():
        return str(path)
    data = load_covtype()
    stream = make_stream(data, StreamConfig(T=T, seed=seed, drift_every=ENVS[env]))
    res = run_algorithm("nb2", data, stream, seed=seed, gamma=0.005, gamma_model=0.1,
                        relearn_at="detector", log_residual=True)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, residual=res["residual"], drift_points=stream.drift_points, rewards=res["rewards"])
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    jobs = list(itertools.product(ENVS, VAL_SEEDS))
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(record, *zip(*jobs)))
    runs = {(e, s): dict(np.load(RAW / f"{e}_seed{s}.npz")) for e, s in jobs}

    rows = []
    for delta, lam in itertools.product(DELTAS, LAMBDAS):
        st_fa = 0
        ns = {"delays": [], "missed": 0, "false_alarms": 0}
        for (env, s), r in runs.items():
            alarms = page_hinkley(r["residual"], delta, float(lam), WARMUP, COOLDOWN)
            sc = score_alarms(alarms, r["drift_points"].tolist(), T)
            if env == "stationary":
                st_fa += sc["false_alarms"]
            else:
                ns["delays"] += [d for d in sc["delays"] if d is not None]
                ns["missed"] += sc["missed"]
                ns["false_alarms"] += sc["false_alarms"]
        rows.append({"delta": delta, "lambda": lam, "stationary_false_alarms": st_fa,
                     "missed": ns["missed"], "nonstationary_false_alarms": ns["false_alarms"],
                     "mean_delay": float(np.mean(ns["delays"])) if ns["delays"] else None,
                     "max_delay": int(np.max(ns["delays"])) if ns["delays"] else None})

    ok = [r for r in rows if r["stationary_false_alarms"] == 0 and r["missed"] == 0
          and r["nonstationary_false_alarms"] == 0]
    chosen = min(ok, key=lambda r: (r["mean_delay"], -r["lambda"])) if ok else None

    n_drifts = sum(len(r["drift_points"]) for (e, _), r in runs.items() if e == "nonstationary")
    md = ["# Detector tuning (validation seeds 100-104; NB2 prediction residuals; Page-Hinkley)", "",
          f"Grid: delta in {DELTAS}, lambda in {LAMBDAS}; warmup {WARMUP:,}, cooldown {COOLDOWN:,}. "
          f"{len(VAL_SEEDS)} stationary runs (2.5M steps each) and {len(VAL_SEEDS)} non-stationary runs "
          f"({n_drifts} drifts in total). An alarm within 100k steps after a drift counts as a detection.", "",
          "Selection rule (fixed in advance): zero false alarms (stationary and non-stationary), no missed drifts, "
          "then smallest mean delay; ties go to the larger lambda.", "",
          f"**Selected: delta = {chosen['delta']}, lambda = {chosen['lambda']}** "
          f"(mean delay {chosen['mean_delay']:,.0f} steps, max {chosen['max_delay']:,})." if chosen else
          "**No setting met the rule.**", "",
          f"{len(ok)} of {len(rows)} settings meet the zero-false-alarm / no-miss rule.", "",
          "| delta | lambda | stationary false alarms | missed drifts | non-stationary false alarms | "
          "mean delay | max delay |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["delta"], r["lambda"])):
        mean_d = "n/a" if r["mean_delay"] is None else f"{r['mean_delay']:,.0f}"
        max_d = "n/a" if r["max_delay"] is None else f"{r['max_delay']:,}"
        md.append(f"| {r['delta']} | {r['lambda']} | {r['stationary_false_alarms']} | {r['missed']} | "
                  f"{r['nonstationary_false_alarms']} | {mean_d} | {max_d} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "detector_tuning.md").write_text("\n".join(md) + "\n")
    (OUT / "detector_tuning.json").write_text(json.dumps({"chosen": chosen, "grid": rows}, indent=2))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()

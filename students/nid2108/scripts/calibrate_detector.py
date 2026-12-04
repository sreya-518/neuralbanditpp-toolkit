"""Calibrate the two Page-Hinkley thresholds for one base model on VALIDATION seeds 100-104 only.

Same recipe as NB2 (scripts/tune_detector.py, scripts/tune_slow_detector.py); the reset and replay settings stay locked.
1. Record the model's residuals in detect-only mode (behavior unchanged) on the stationary, abrupt (cycle drift every
   500k) and gradual (same, phased in over 100k) streams.
2. Fast test (rule fixed in advance): zero false alarms on stationary and abrupt, no missed abrupt drift (alarm within
   100k); then smallest mean delay; ties go to the larger lambda.
3. Slow test, with the chosen fast test running next to it (rule fixed in advance): zero false alarms on stationary,
   abrupt and gradual, no missed gradual drift (alarm within 200k); then smallest mean gradual delay, ties to the
   larger lambda. If nothing passes: keep zero stationary false alarms and pick the fewest (missed gradual + false
   alarms), ties to the larger lambda; report it as a near miss.

Usage:  python scripts/calibrate_detector.py nb3 [--workers 12]
Outputs: results/raw/calibrate_<variant>/*.npz, results/summary/detector_calibration_<variant>.{md,json}
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nbandit import StreamConfig, load_covtype, make_stream
from nbandit.algos import run_algorithm
from nbandit.data import PROJECT_ROOT
from nbandit.detectors import page_hinkley_dual, score_alarms

VAL_SEEDS = [100, 101, 102, 103, 104]
T = 2_500_000
WARMUP = COOLDOWN = 50_000
TRANSITION = 100_000
STREAMS = {"stationary": dict(drift_every=None), "abrupt": dict(drift_every=500_000),
           "gradual": dict(drift_every=500_000, transition=TRANSITION)}
WINDOW = {"stationary": 0, "abrupt": 100_000, "gradual": 100_000 + TRANSITION}
PARAMS = {"nb1": dict(hidden=25, lr=0.1, gamma=0.005), "nb2": dict(gamma=0.005, gamma_model=0.1),
          "nb3": dict(gamma=0.005, gamma_model=0.1)}
FAST_D = [0.05, 0.1, 0.2, 0.3, 0.5]
FAST_L = [5, 10, 20, 50, 100]
SLOW_D = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
SLOW_L = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
OFF = 1e300  # disables a test


def record(variant, env, seed):
    raw = PROJECT_ROOT / "results" / "raw" / f"calibrate_{variant}"
    path = raw / f"{env}_seed{seed}.npz"
    if not path.exists():
        data = load_covtype()
        stream = make_stream(data, StreamConfig(T=T, seed=seed, **STREAMS[env]))
        res = run_algorithm(variant, data, stream, seed=seed, relearn_at="detector", log_residual=True,
                            **PARAMS[variant])
        raw.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, residual=res["residual"], drift_points=stream.drift_points)
    return str(path)


def evaluate(runs, envs, df, lf, ds, ls):
    out = {}
    for env in envs:
        fa = missed = 0
        delays = []
        for r in runs[env]:
            al, _ = page_hinkley_dual(r["residual"], df, float(lf), ds, float(ls), WARMUP, COOLDOWN)
            sc = score_alarms(al, r["drift_points"].tolist(), T, match_window=WINDOW[env])
            fa += sc["false_alarms"]
            missed += sc["missed"]
            delays += [d for d in sc["delays"] if d is not None]
        out[env] = {"false_alarms": fa, "missed": missed, "mean_delay": float(np.mean(delays)) if delays else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=list(PARAMS))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = list(itertools.product([args.variant], STREAMS, VAL_SEEDS))
    with ProcessPoolExecutor(args.workers) as ex:
        paths = list(ex.map(record, *zip(*jobs)))
    runs = {env: [] for env in STREAMS}
    for (_, env, _), p in zip(jobs, paths):
        runs[env].append(dict(np.load(p)))

    fast_rows = []
    for df, lf in itertools.product(FAST_D, FAST_L):
        fast_rows.append({"delta": df, "lambda": lf, **evaluate(runs, ["stationary", "abrupt"], df, lf, 0.0, OFF)})
    ok = [r for r in fast_rows if r["stationary"]["false_alarms"] == 0 and r["abrupt"]["false_alarms"] == 0
          and r["abrupt"]["missed"] == 0]
    fast = min(ok, key=lambda r: (r["abrupt"]["mean_delay"], -r["lambda"])) if ok else None
    if fast is None:
        raise SystemExit("No fast setting meets the rule; stop and report.")

    slow_rows = []
    for ds, ls in itertools.product(SLOW_D, SLOW_L):
        slow_rows.append({"delta_s": ds, "lambda_s": ls,
                          **evaluate(runs, list(STREAMS), fast["delta"], fast["lambda"], ds, ls)})
    ok_s = [r for r in slow_rows if all(r[e]["false_alarms"] == 0 for e in STREAMS) and r["gradual"]["missed"] == 0]
    if ok_s:
        slow, status = min(ok_s, key=lambda r: (r["gradual"]["mean_delay"], -r["lambda_s"])), "passes the rule"
    else:
        cand = [r for r in slow_rows if r["stationary"]["false_alarms"] == 0 and r["gradual"]["mean_delay"] is not None]
        slow = min(cand, key=lambda r: (r["gradual"]["missed"] + sum(r[e]["false_alarms"] for e in STREAMS),
                                        -r["lambda_s"])) if cand else None
        status = "near miss (no setting passes the rule)"

    v = args.variant.upper()
    md = [f"# Detector calibration for {v} (validation seeds 100-104; detect-only residuals)", "",
          "Rules fixed in advance: see the script docstring.", "",
          f"**Fast test: delta = {fast['delta']}, lambda = {fast['lambda']}** "
          f"(abrupt mean delay {fast['abrupt']['mean_delay']:,.0f} steps; {len(ok)} of {len(fast_rows)} pass).", "",
          (f"**Slow test: delta_s = {slow['delta_s']}, lambda_s = {slow['lambda_s']}**, {status} "
           f"(gradual: {slow['gradual']['missed']} missed, mean delay {slow['gradual']['mean_delay']:,.0f}; "
           f"false alarms stationary/abrupt/gradual = {slow['stationary']['false_alarms']}/"
           f"{slow['abrupt']['false_alarms']}/{slow['gradual']['false_alarms']})." if slow else
           "**Slow test: no usable setting.**"), "",
          "## Fast test grid", "", "| delta | lambda | stationary FA | abrupt FA | abrupt missed | mean delay |",
          "|---|---|---|---|---|---|"]
    for r in fast_rows:
        d = r["abrupt"]["mean_delay"]
        md.append(f"| {r['delta']} | {r['lambda']} | {r['stationary']['false_alarms']} | {r['abrupt']['false_alarms']} | "
                  f"{r['abrupt']['missed']} | {'n/a' if d is None else f'{d:,.0f}'} |")
    md += ["", "## Slow test grid (with the chosen fast test)", "",
           "| delta_s | lambda_s | stationary FA | abrupt FA | abrupt missed | gradual FA | gradual missed | gradual delay |",
           "|---|---|---|---|---|---|---|---|"]
    for r in slow_rows:
        d = r["gradual"]["mean_delay"]
        md.append(f"| {r['delta_s']} | {r['lambda_s']} | {r['stationary']['false_alarms']} | {r['abrupt']['false_alarms']} | "
                  f"{r['abrupt']['missed']} | {r['gradual']['false_alarms']} | {r['gradual']['missed']} | "
                  f"{'n/a' if d is None else f'{d:,.0f}'} |")
    out = PROJECT_ROOT / "results" / "summary"
    (out / f"detector_calibration_{args.variant}.md").write_text("\n".join(md) + "\n")
    (out / f"detector_calibration_{args.variant}.json").write_text(
        json.dumps({"fast": fast, "slow": slow, "slow_status": status, "fast_grid": fast_rows, "slow_grid": slow_rows},
                   indent=2))
    print("\n".join(md[:7]))


if __name__ == "__main__":
    main()

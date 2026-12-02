"""Reproduce the Forest Cover Type experiments of Allesiardo et al. (2014).

Usage (from the repo root):
    python scripts/run_covtype.py --quick              # ~5 min smoke test
    python scripts/run_covtype.py                      # full paper protocol
    python scripts/run_covtype.py --setting drift      # only the non-stationary run

Each (setting, algorithm, run) is saved to results/covtype/raw/ as it finishes, so an
interrupted job can simply be restarted and will skip what is already done.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nbr import covtype  # noqa: E402
from nbr.runner import run_algo  # noqa: E402

PAPER_ALGOS = ["Random", "Banditron", "LinUCB", "CTS", "NB1", "NB2", "NB3"]
IPS_ALGOS = ["NB1-noIPS", "NB2-noIPS", "NB3-noIPS", "NB1-eq1", "NB2-eq1", "NB3-eq1"]
CLIP_ALGOS = ["NB1-clip10", "NB2-clip10", "NB3-clip10"]  # optional: --algos ...
OURS = ["DisCo", "DisCo+eps", "DisCo+S"]
# ablations of the recommended configuration DisCo+S (each removes one component;
# plain "DisCo" = DisCo+S without the staleness bonus is part of the main run)
ABLATIONS = ["DisCo+S-noBonus", "DisCo+S-uniform", "DisCo+S-noDiscount", "DisCo+S+Boot"]

SAVE_EVERY = 5000  # store the cumulative-reward curve every 5k steps
LAST = 100000      # the paper reports accuracy on the last 100k predictions

_DATA = {}


def load_data(synthetic):
    """Shuffle once with a fixed seed (the paper uses a shuffled dataset)."""
    if synthetic:
        X, y = covtype.synthetic()
    else:
        X, y = covtype.load_raw()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    X = X[perm]
    y = y[perm]
    idx, val, D = covtype.encode(X)
    return idx, val, D, y


def _init_worker(synthetic, n_segments):
    idx, val, D, y = load_data(synthetic)
    R = covtype.reward_table(y, n_segments=n_segments)
    _DATA["idx"] = idx
    _DATA["val"] = val
    _DATA["D"] = D
    _DATA["R"] = R


def make_stream(n, T, drift_every, run):
    """Each run starts at a random position and plays the dataset in a loop."""
    rng = np.random.default_rng(1000 + run)
    start = int(rng.integers(n))
    rows = ((start + np.arange(T)) % n).astype(np.int64)
    if drift_every > 0:
        seg = (np.arange(T) // drift_every).astype(np.int64)
    else:
        seg = np.zeros(T, dtype=np.int64)
    return rows, seg


def one_job(name, run, T, drift_every, out_path):
    idx = _DATA["idx"]
    val = _DATA["val"]
    D = _DATA["D"]
    R = _DATA["R"]
    rows, seg = make_stream(idx.shape[0], T, drift_every, run)
    rew, act, secs, extra = run_algo(name, idx, val, D, R, rows, seg, seed=run)
    cum = np.cumsum(rew, dtype=np.float64)
    curve = cum[SAVE_EVERY - 1::SAVE_EVERY]
    acc_last = float(rew[-LAST:].mean())
    np.savez_compressed(out_path, curve=curve, acc_last=acc_last, secs=secs, T=T,
                        drift_every=drift_every)
    return name, run, acc_last, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["stationary", "drift", "both"], default="both")
    ap.add_argument("--algos", nargs="*", default=None,
                    help="default: paper algorithms + IPS variants + DisCo")
    ap.add_argument("--ablations", action="store_true",
                    help="run only the DisCo ablations")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--T", type=int, default=2_500_000)
    ap.add_argument("--drift_every", type=int, default=500_000)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                    help="parallel processes (each needs ~0.5 GB RAM); default min(4, cores-1)")
    ap.add_argument("--quick", action="store_true", help="200k steps, 2 runs")
    ap.add_argument("--synthetic", action="store_true", help="stand-in data, no download")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "covtype"))
    args = ap.parse_args()

    if args.quick:
        args.T = 200_000
        args.runs = 2
        args.drift_every = 50_000
    algos = args.algos
    if algos is None:
        algos = PAPER_ALGOS + IPS_ALGOS + OURS
    if args.ablations:
        algos = ABLATIONS
    settings = ["stationary", "drift"] if args.setting == "both" else [args.setting]

    tag = "quick" if args.quick else "full"
    if args.synthetic:
        tag += "_synthetic"
    raw_dir = os.path.join(args.out, tag, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print("Loading Forest Cover Type (first run downloads ~11 MB via scikit-learn)...")
    n_segments = max(1, (args.T - 1) // args.drift_every + 1)
    _init_worker(args.synthetic, n_segments)  # also warms the download cache
    print("rows=%d  features=%d  actions=7" % (_DATA["idx"].shape[0], _DATA["D"]))

    # compile every numba kernel once here, so the workers load it from the cache
    # instead of all compiling at the same time (which can exhaust memory on Windows)
    print("Compiling kernels (one-off, ~1 min)...")
    warm_rows, warm_seg = make_stream(_DATA["idx"].shape[0], 500, 0, 0)
    for name in algos:
        run_algo(name, _DATA["idx"], _DATA["val"], _DATA["D"], _DATA["R"], warm_rows,
                 warm_seg, seed=0)

    jobs = []
    for setting in settings:
        drift_every = args.drift_every if setting == "drift" else 0
        for name in algos:
            for run in range(args.runs):
                path = os.path.join(raw_dir, "%s__%s__run%d.npz" % (setting, name, run))
                if os.path.exists(path):
                    continue
                jobs.append((name, run, args.T, drift_every, path, setting))
    print("%d jobs to run with %d worker processes" % (len(jobs), args.workers))
    if not jobs:
        print("Nothing to do. Plot with: python scripts/plot_covtype.py --tag %s" % tag)
        return

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.synthetic, n_segments)) as ex:
        futures = {}
        for j in jobs:
            f = ex.submit(one_job, j[0], j[1], j[2], j[3], j[4])
            futures[f] = j
        for f in as_completed(futures):
            j = futures[f]
            name, run, acc, secs = f.result()
            done += 1
            elapsed = (time.time() - t0) / 60
            print("[%3d/%d] %-10s %-11s run %d  acc(last 100k)=%.3f  %.0fs  (%.1f min elapsed)"
                  % (done, len(jobs), j[5], name, run, acc, secs, elapsed), flush=True)
    print("Done. Plot with: python scripts/plot_covtype.py --tag %s" % tag)


if __name__ == "__main__":
    main()

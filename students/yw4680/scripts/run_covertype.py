"""Forest Cover experiments: reproduction of NeuralBandit1-3 and baselines on
the stationary and the class-rotation (drift) streams, plus NeuralBandit++
and its ablations.  One .npz per (setting, algorithm, seed) in
results/covertype/; finished runs are skipped, so the script can be resumed.

    python scripts/run_covertype.py --workers 16
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nbpp.algorithms import make_policy  # noqa: E402
from nbpp.envs.covertype import N_ARMS, N_FEATURES, load_covertype  # noqa: E402
from nbpp.evaluation.runner import run_covertype  # noqa: E402

OUT = os.path.join(ROOT, "results", "covertype")


def slug(name):
    return name.replace("+", "p").replace("/", "").replace(" ", "_")


def job(spec):
    setting, algo, params, seed, T, drift_every, bin_size = spec
    path = os.path.join(OUT, f"{setting}__{slug(algo)}__seed{seed}.npz")
    if os.path.exists(path):
        return path, None
    idx, y = load_covertype(os.path.join(ROOT, "data"))
    start = int(np.random.default_rng(seed).integers(len(y)))   # same start for all algos
    policy = make_policy(algo, N_FEATURES, N_ARMS, sparse=True, seed=seed, **params)
    t0 = time.time()
    hits = run_covertype(policy, idx, y, T, start, drift_every, bin_size)
    runtime = time.time() - t0
    np.savez(path, hits=hits, runtime=runtime, bin_size=bin_size, T=T,
             drift_every=drift_every, start=start)
    return path, runtime


def build_jobs(cfg, groups):
    jobs = []
    for g in groups:
        grp = cfg["groups"][g]
        for setting in grp["settings"]:
            s = cfg["settings"][setting]
            for algo, params in grp["algos"].items():
                for seed in grp["seeds"]:
                    jobs.append((setting, algo, params, seed, s["T"], s["drift_every"],
                                 cfg["bin_size"]))
    # longest jobs first for better load balancing
    cost = {"NB++": 5.0, "NB2": 2.3, "NB3": 2.4, "NeuralTS": 1.7}
    jobs.sort(key=lambda j: -j[4] * cost.get(j[1].split(" w/o")[0], 1.0))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "covertype.json"))
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--groups", nargs="+",
                    default=["baselines", "diagnostics", "proposed", "ablations"])
    ap.add_argument("--reverse", action="store_true",
                    help="process the queue from the end (lets a second pool share the work)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    load_covertype(os.path.join(ROOT, "data"))        # build the cache once
    jobs = build_jobs(cfg, args.groups)
    if args.reverse:
        jobs = jobs[::-1]
    print(f"{len(jobs)} runs on {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (path, rt) in enumerate(pool.imap_unordered(job, jobs), 1):
            if rt is not None:
                print(f"[{i}/{len(jobs)}] {os.path.basename(path)} {rt:.0f}s "
                      f"(elapsed {time.time() - t0:.0f}s)", flush=True)

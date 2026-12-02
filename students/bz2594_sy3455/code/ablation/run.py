"""Play NB2 and NB3 with combinations of the three improvements (ablation_bandit.py) on the same Forest Cover Type
streams as reproduce/run.py and save their cumulative regret every EVERY steps.

    python ablation/run.py                                 # rows 4-7 of issue #8: 4 configs x 2 algorithms x 2 streams x 10 seeds, T = 2.5M
    python ablation/run.py --seeds 5 --seed-offset 5       # only seeds 5-9, e.g. on a second machine
    python ablation/run.py --T 50000 --seeds 2 --out DIR   # smoke test

Rows 1, 2, 3 and 8 reuse the results of improvement/shared_committee, improvement/logit_bce, improvement/adamw and
reproduce. Their configs can still be run here (--configs shared bce adamw baseline) to check that they match.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per process: runs are parallelised across processes

import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from ablation.ablation_bandit import AblationNeuralBandit  # noqa: E402
from reproduce import data  # noqa: E402

# Same stream and regret as reproduce/run.py
OPT = 0.93  # accuracy of the offline policy the regret is measured against (Sec. 5)
DRIFT = 500_000  # non-stationary stream: every DRIFT steps each class k becomes k + 1 (mod 7)
EVERY = 10_000  # record the regret curve every EVERY steps

# (shared, bce, adamw) of each row of issue #8
CONFIGS = {
    "shared": (True, False, False),  # row 1
    "bce": (False, True, False),  # row 2
    "adamw": (False, False, True),  # row 3
    "shared_bce": (True, True, False),  # row 4
    "shared_adamw": (True, False, True),  # row 5
    "bce_adamw": (False, True, True),  # row 6
    "shared_bce_adamw": (True, True, True),  # row 7
    "baseline": (False, False, False),  # row 8
}
NEW = ("shared_bce", "shared_adamw", "bce_adamw", "shared_bce_adamw")  # rows 4-7, run by default


def run(algo, config, drift, seed, T, out):
    """One run: start at a random position of the shuffled data and loop over it for T steps."""
    idx, y = data.load()
    rng = np.random.default_rng(seed)
    bandit = AblationNeuralBandit(data.K, data.D, rng, algo == "nb3", *CONFIGS[config])
    start = rng.integers(len(y))
    curve, total, t0 = np.zeros(T // EVERY + 1), 0, time.time()
    for t in range(T):
        i = (start + t) % len(y)
        label = (y[i] + t // DRIFT) % data.K if drift else y[i]
        k = bandit.select(idx[i])
        r = int(k == label)
        bandit.update(idx[i], k, r)
        total += r
        if (t + 1) % EVERY == 0:
            curve[(t + 1) // EVERY] = OPT * (t + 1) - total
    np.save(os.path.join(out, f"{algo}_{config}_{'nonstat' if drift else 'stat'}_seed{seed}.npy"), curve)
    return algo, config, drift, seed, time.time() - t0


def job(args):
    return run(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2_500_000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(NEW))
    ap.add_argument("--algos", nargs="+", choices=("nb2", "nb3"), default=["nb2", "nb3"])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    if a.T <= 0 or a.T % EVERY:
        ap.error(f"T must be a positive multiple of {EVERY}")
    data.load()  # download and preprocess once, before the workers start
    os.makedirs(a.out, exist_ok=True)
    seeds = range(a.seed_offset, a.seed_offset + a.seeds)
    jobs = [(n, c, d, s, a.T, a.out) for c in a.configs for n in a.algos for d in (False, True) for s in seeds]
    with Pool(a.jobs) as pool:
        for n, c, d, s, sec in pool.imap_unordered(job, jobs):
            print(f"{n} {c:16s} {'nonstat' if d else 'stat':7s} seed {s}: {sec / 60:.1f} min", flush=True)

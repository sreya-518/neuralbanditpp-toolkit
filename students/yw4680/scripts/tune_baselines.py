"""Light tuning of the baselines' exploration hyper-parameters on a short
prefix of the stationary Forest Cover stream, from a start position no
evaluation run uses (seed 999).  Results: results/tuning_covertype.json

    python scripts/tune_baselines.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nbpp.algorithms import make_policy  # noqa: E402
from nbpp.envs.covertype import load_covertype  # noqa: E402
from nbpp.evaluation.runner import run_covertype  # noqa: E402

T = 50_000
GRID = ([("NeuralTS", {"lr": lr, "nu": nu}) for lr in (0.002, 0.01, 0.03) for nu in (0.01, 0.1, 1.0)]
        + [("LinUCB", {"alpha": a}) for a in (0.05, 0.25, 1.0)]
        + [("LinTS", {"v": v}) for v in (0.05, 0.25, 1.0)]
        + [("Banditron", {"gamma": g}) for g in (0.005, 0.02, 0.05)])


def job(cfg):
    name, kw = cfg
    idx, y = load_covertype(os.path.join(ROOT, "data"))
    start = int(np.random.default_rng(999).integers(len(y)))
    hits = run_covertype(make_policy(name, 94, 7, sparse=True, seed=999, **kw),
                         idx, y, T, start, bin_size=T)
    return name, kw, float(hits[0] / T)


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(min(18, len(GRID))) as pool:
        res = pool.map(job, GRID)
    for r in res:
        print(r)
    best = {}
    for name, kw, acc in res:
        if name not in best or acc > best[name][1]:
            best[name] = (kw, acc)
    print("best:", best)
    with open(os.path.join(ROOT, "results", "tuning_covertype.json"), "w") as f:
        json.dump({"T": T, "runs": res, "best": best}, f, indent=1)

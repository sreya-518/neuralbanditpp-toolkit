"""LLM-routing experiments on RouterBench.

    python scripts/run_routing.py --exp tune      # baselines' hyper-parameters (offline split)
    python scripts/run_routing.py --exp main      # stationary stream, lam = 0.1
    python scripts/run_routing.py --exp pareto    # cost-quality trade-off, several lam
    python scripts/run_routing.py --exp drift     # new model / price cut / task shift
    python scripts/run_routing.py --exp ablation  # NB++ components, context encoder

Protocol: stream seeds 0-1 were used while developing NB++, so every reported
run uses fresh seeds (2-11).  Baseline hyper-parameters are tuned on bandit
streams over the labelled offline split, never on the evaluation stream.
Each run is saved under results/routing/<exp>/ (names: nbpp/evaluation/naming.py)
with per-bin (100 rounds) sums; finished runs are skipped.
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
from nbpp.algorithms import FixedArm, KNNRouter, make_policy  # noqa: E402
from nbpp.envs.routing import C_MAX, SCENARIOS, Scenario, load_routing  # noqa: E402
from nbpp.evaluation.naming import routing_file  # noqa: E402
from nbpp.evaluation.runner import run_routing  # noqa: E402

RES = os.path.join(ROOT, "results", "routing")
BIN = 100
EVAL_SEEDS = list(range(2, 12))
NBPP = {"discount": 0.999, "scale": 0.25, "replay": 8, "window": 2000}
_DATA = {}


def get_data(rep="emb"):
    if rep not in _DATA:
        _DATA[rep] = load_routing(os.path.join(ROOT, "data"), rep=rep)
    return _DATA[rep]


def tuned():
    path = os.path.join(RES, "tuning.json")
    best = json.load(open(path))["best"] if os.path.exists(path) else {}
    return lambda name: best.get(name, {})


def make(algo, params, data, sc, lam):
    """Build a router for scenario ``sc``; ``algo`` may be a learner or a
    non-learning reference (kNN router, fixed model)."""
    K0 = sc.n_init_arms
    params = dict(params)
    seed = params.pop("seed")
    if algo.startswith("kNN"):
        off = data.offline
        arms = sc.arm_perm[:K0]
        return KNNRouter(data.X[off], data.Q[off][:, arms], data.Ct[off][:, arms], lam, C_MAX,
                         price_aware="price-aware" in algo, **params)
    if algo.startswith("Always "):
        model = algo[len("Always "):]
        return FixedArm(int(np.flatnonzero(sc.arm_perm == data.arm(model))[0]), algo)
    return make_policy(algo, data.X.shape[1], K0, seed=seed, **params)


def job(spec):
    exp, scen, lam, algo, params, seed, rep = spec
    out_dir = os.path.join(RES, exp)
    path = os.path.join(out_dir, routing_file(scen, lam, algo, rep, seed))
    if os.path.exists(path):
        return path, None
    data = get_data(rep)
    sc = SCENARIOS[scen](data, seed)
    policy = make(algo, dict(params, seed=seed), data, sc, lam)
    t0 = time.time()
    res = run_routing(policy, data, sc, lam)
    runtime = time.time() - t0
    T, K = len(res["arm"]), len(sc.arm_perm)
    nb = -(-T // BIN)
    b = np.arange(T) // BIN
    sums = {k: np.bincount(b, weights=res[k], minlength=nb) for k in ("util", "best", "quality", "cost")}
    counts = np.zeros((nb, K))
    np.add.at(counts, (b, res["arm"]), 1)
    np.savez(path, **sums, counts=counts, models=np.array([data.models[i] for i in sc.arm_perm]),
             T=T, bin=BIN, change_t=-1 if sc.change_t is None else sc.change_t,
             runtime=runtime, algo=algo, scenario=scen, lam=lam, seed=seed, rep=rep)
    return path, runtime


# ---------------------------------------------------------------- experiments
LEARNERS = ["NB1", "NB2", "NB3", "NB++", "LinUCB", "LinTS", "NeuralTS"]


def specs(exp):
    p = tuned()
    params = {a: dict(p(a)) for a in LEARNERS}
    params["NB++"] = dict(NBPP)
    params["kNN router"] = dict(p("kNN router"))
    params["kNN router (price-aware)"] = dict(p("kNN router"))
    out = []
    if exp == "main":
        for a in LEARNERS + ["Random", "kNN router", "Always GPT-4"]:
            for s in EVAL_SEEDS:
                out.append(("main", "stationary", 0.1, a, params.get(a, {}), s, "emb"))
    elif exp == "pareto":
        for lam in (0.0, 0.03, 0.3, 1.0):
            for a in ["NB3", "NB++", "LinUCB", "NeuralTS", "kNN router"]:
                for s in EVAL_SEEDS[:3]:
                    out.append(("pareto", "stationary", lam, a, params[a], s, "emb"))
    elif exp == "drift":
        for scen in ("new_model", "price_cut", "task_shift"):
            algos = ["NB2", "NB3", "NB++", "LinUCB", "LinTS", "NeuralTS", "kNN router"]
            if scen == "price_cut":
                algos.append("kNN router (price-aware)")
            for a in algos:
                for s in EVAL_SEEDS[:5]:
                    out.append(("drift", scen, 0.1, a, params[a], s, "emb"))
    elif exp == "ablation":
        for scen in ("stationary", "new_model", "price_cut", "task_shift"):
            for a in ["NB++ w/o TS", "NB++ w/o replay", "NB++ w/o discount",
                      "NB++ w/o bootstrap", "NB++ w/o optimism"]:
                for s in EVAL_SEEDS[:5]:
                    kw = {k: v for k, v in NBPP.items()
                          if not (a.endswith("discount") and k == "discount")
                          and not (a.endswith("replay") and k == "replay")}
                    out.append(("ablation", scen, 0.1, a, kw, s, "emb"))
        for scen in ("stationary", "new_model", "price_cut", "task_shift"):  # diagnostics
            for s in EVAL_SEEDS[:5]:
                out.append(("ablation", scen, 0.1, "NB3 w/o IPW", {}, s, "emb"))
                lean = {k: v for k, v in NBPP.items() if k != "discount"}
                out.append(("ablation", scen, 0.1, "NB++ lean", lean, s, "emb"))
        for a in ["NB++", "LinUCB"]:                       # context encoder
            for s in EVAL_SEEDS[:5]:
                out.append(("ablation", "stationary", 0.1, a, params[a], s, "lsa"))
    return out


# ---------------------------------------------------------------- tuning
TUNE_GRID = ([("LinUCB", {"alpha": a}) for a in (0.05, 0.25, 1.0)]
             + [("LinTS", {"v": v}) for v in (0.05, 0.25, 1.0)]
             + [("NeuralTS", {"lr": lr, "nu": nu}) for lr in (0.003, 0.01, 0.03)
                for nu in (0.01, 0.1, 1.0)])


def tune_job(spec):
    algo, kw, seed = spec
    data = get_data()
    rng = np.random.default_rng(5000 + seed)
    order = np.concatenate([rng.permutation(data.offline) for _ in range(2)])
    K = len(data.models)
    sc = Scenario("tune", order, np.arange(K), K)
    res = run_routing(make_policy(algo, data.X.shape[1], K, seed=seed, **kw), data, sc, 0.1)
    return algo, kw, seed, float(res["util"].mean())


def tune_knn(data, lam=0.1, ks=(10, 25, 50, 100), folds=5):
    off = data.offline
    fold = np.random.default_rng(0).permutation(len(off)) % folds
    scores = {}
    for k in ks:
        tot = []
        for f in range(folds):
            tr, te = off[fold != f], off[fold == f]
            r = KNNRouter(data.X[tr], data.Q[tr], data.Ct[tr], lam, C_MAX, k=k)
            U = data.Q[te] - lam * np.minimum(data.Ct[te], C_MAX)
            tot += [U[i, r.select(data.X[j])] for i, j in enumerate(te)]
        scores[k] = float(np.mean(tot))
    return scores


def run_tuning(workers):
    jobs = [(a, kw, s) for a, kw in TUNE_GRID for s in range(3)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(tune_job, jobs)
    agg = {}
    for a, kw, s, u in res:
        agg.setdefault((a, json.dumps(kw, sort_keys=True)), []).append(u)
    best = {}
    for (a, kw), us in agg.items():
        if a not in best or np.mean(us) > best[a][1]:
            best[a] = (json.loads(kw), float(np.mean(us)))
    knn = tune_knn(get_data())
    kbest = max(knn, key=knn.get)
    out = {"runs": [[a, kw, float(np.mean(us))] for (a, kw), us in agg.items()],
           "knn_cv": knn, "best": {a: kw for a, (kw, _) in best.items()}}
    out["best"]["kNN router"] = {"k": kbest}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "tuning.json"), "w"), indent=1)
    print(json.dumps(out["best"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["tune", "main", "pareto", "drift", "ablation"])
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    args = ap.parse_args()
    if args.exp == "tune":
        run_tuning(args.workers)
        sys.exit()
    jobs = specs(args.exp)
    os.makedirs(os.path.join(RES, args.exp), exist_ok=True)
    print(f"{len(jobs)} runs on {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (path, rt) in enumerate(pool.imap_unordered(job, jobs), 1):
            if rt is not None:
                print(f"[{i}/{len(jobs)}] {os.path.basename(path)} {rt:.0f}s "
                      f"(elapsed {time.time() - t0:.0f}s)", flush=True)

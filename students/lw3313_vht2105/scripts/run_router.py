"""Cost-aware LLM routing on RouterBench with NeuralBandit, DisCo and baselines.

    python scripts/run_router.py --quick              # ~5 min check
    python scripts/run_router.py                      # main experiment (lambda = 1)
    python scripts/run_router.py --sweep              # cost-quality trade-off (lambda sweep)

Needs data/routerbench_0shot.pkl (Hugging Face: withmartian/routerbench). The first run
embeds every prompt with all-MiniLM-L6-v2 (downloaded automatically by
sentence-transformers) and caches the result in data/.

Every job is saved to results/router/<tag>/raw/ as it finishes; reruns skip done jobs.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nbr import router  # noqa: E402
from nbr.runner import run_algo  # noqa: E402

ALGOS = ["Random", "LinUCB", "NB2", "NB2-eq1", "NB2-noIPS", "NB3-eq1", "DisCo",
         "DisCo-noBonus", "DisCo+eps", "DisCo+S"]
SCENARIOS = ["stationary", "price_drop", "degrade", "launch"]
ABLATIONS = ["DisCo+S-noBonus", "DisCo+S-uniform", "DisCo+S-noDiscount", "DisCo+S+Boot"]
SWEEP_LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
SWEEP_ALGOS = ["LinUCB", "NB2-noIPS", "DisCo", "DisCo+eps", "DisCo+S"]
SAVE_EVERY = 500

_DATA = {}


def load_inputs(synthetic, encoder):
    if synthetic:
        E, task, models, scores, costs = router.synthetic()
    else:
        prompts, task, models, scores, costs = router.load_routerbench()
        cache = os.path.join(ROOT, "data", "emb_%s_64.npy" % encoder)
        E = router.encode_prompts(prompts, method=encoder, dim=64, cache=cache)
    idx, val, D = router.to_sparse_inputs(E)
    return idx, val, D, task, models, scores, costs


def _init_worker(synthetic, encoder):
    idx, val, D, task, models, scores, costs = load_inputs(synthetic, encoder)
    names, group = router.task_groups(task)
    _DATA.update(idx=idx, val=val, D=D, task=task, models=models, scores=scores,
                 costs=costs, task_names=names, task_group=group)


def one_job(name, scenario, lam, run, T, out_path):
    scores = _DATA["scores"]
    costs = _DATA["costs"]
    n = scores.shape[0]
    sc = router.build_scenario(scores, costs, lam, T, scenario)
    rng = np.random.default_rng(2000 + run)
    order = rng.permutation(n)
    rows = order[np.arange(T) % n].astype(np.int64)  # each pass sees every prompt once
    seg = sc["seg"]
    af = sc["active_from"]
    rew, act, secs, extra = run_algo(name, _DATA["idx"], _DATA["val"], _DATA["D"],
                                     sc["R"], rows, seg, seed=run, active_from=af)
    act = act.astype(np.int64)
    t = np.arange(T)
    Rt = sc["R"][seg, rows, :].astype(np.float64)
    avail = t[:, None] >= af[None, :]
    oracle = np.where(avail, Rt, -np.inf).max(1)
    score = sc["S"][seg, rows, act].astype(np.float64)
    cost = sc["C"][seg, rows, act].astype(np.float64)
    K = scores.shape[1]
    counts = np.zeros((2, K), dtype=np.int64)  # action counts, first / second half
    half = T // 2
    for k in range(K):
        counts[0, k] = int(np.sum(act[:half] == k))
        counts[1, k] = int(np.sum(act[half:] == k))
    # best fixed model in hindsight (only models available all along)
    fixed = np.where(avail, Rt, np.nan)
    fixed_mean = np.nanmean(fixed, axis=0)
    # per-task totals (RouterBench eval_name grouped into benchmarks, e.g. all MMLU
    # subjects -> "MMLU"), so results can be broken down by question-answering subset
    tg = _DATA["task_group"][rows]
    names = _DATA["task_names"]
    G = len(names)
    task_n = np.bincount(tg, minlength=G).astype(np.float64)
    task_reward = np.bincount(tg, weights=rew.astype(np.float64), minlength=G)
    task_oracle = np.bincount(tg, weights=oracle, minlength=G)
    task_score = np.bincount(tg, weights=score, minlength=G)
    task_cost = np.bincount(tg, weights=cost, minlength=G)
    task_fixed = np.zeros((G, K))          # summed reward of each fixed model, per task
    task_counts = np.zeros((G, K), dtype=np.int64)  # queries sent to each model, per task
    for k in range(K):
        task_fixed[:, k] = np.bincount(tg, weights=np.nan_to_num(fixed[:, k]), minlength=G)
        task_counts[:, k] = np.bincount(tg[act == k], minlength=G)
    s = slice(SAVE_EVERY - 1, None, SAVE_EVERY)
    np.savez_compressed(
        out_path,
        cum_reward=np.cumsum(rew, dtype=np.float64)[s],
        cum_oracle=np.cumsum(oracle)[s],
        cum_score=np.cumsum(score)[s],
        cum_cost=np.cumsum(cost)[s],
        counts=counts, fixed_mean=fixed_mean, secs=secs, T=T, lam=lam,
        model_acc=scores.mean(0), model_cost=costs.mean(0),
        info=sc["info"], models=np.array(_DATA["models"]),
        task_names=np.array(names), task_n=task_n, task_reward=task_reward,
        task_oracle=task_oracle, task_score=task_score, task_cost=task_cost,
        task_fixed=task_fixed, task_counts=task_counts)
    return name, scenario, lam, run, float(rew.mean()), float(score.mean()), secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="*", default=None)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--lam", type=float, default=1.0, help="cost weight lambda")
    ap.add_argument("--sweep", action="store_true", help="lambda sweep, stationary only")
    ap.add_argument("--ablations", action="store_true", help="DisCo+S ablations only")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--T", type=int, default=100_000)
    ap.add_argument("--encoder", choices=["minilm", "tfidf"], default="minilm")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--quick", action="store_true", help="20k steps, 2 runs")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default=None,
                    help="results sub-folder (default: full / quick); use a new tag to "
                         "rerun methods without skipping existing results")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "router"))
    args = ap.parse_args()

    if args.quick:
        args.T = 20_000
        args.runs = 2
    tag = "quick" if args.quick else "full"
    if args.synthetic:
        tag += "_synthetic"
    if args.tag:
        tag = args.tag
    raw =os.path.join(args.out, tag, "raw")
    os.makedirs(raw, exist_ok=True)

    print("Loading RouterBench and prompt embeddings (first run embeds all prompts)...")
    _init_worker(args.synthetic, args.encoder)
    n, K = _DATA["scores"].shape
    print("prompts=%d  models=%d  input dim=%d" % (n, K, _DATA["D"]))
    for k in range(K):
        print("  %-38s acc=%.3f  mean cost=$%.5f" % (_DATA["models"][k],
              _DATA["scores"][:, k].mean(), _DATA["costs"][:, k].mean()))

    jobs = []
    if args.sweep:
        algos = args.algos or SWEEP_ALGOS
        for lam in SWEEP_LAMBDAS:
            for name in algos:
                for run in range(args.runs):
                    jobs.append((name, "stationary", lam, run))
    else:
        algos = args.algos or ALGOS
        if args.ablations:
            algos = ABLATIONS
        for scenario in (args.scenarios or SCENARIOS):
            for name in algos:
                for run in range(args.runs):
                    jobs.append((name, scenario, args.lam, run))

    print("Compiling kernels (one-off)...")
    for name in sorted(set(j[0] for j in jobs)):
        sc = router.build_scenario(_DATA["scores"], _DATA["costs"], 1.0, 300)
        rows = np.arange(300, dtype=np.int64) % n
        run_algo(name, _DATA["idx"], _DATA["val"], _DATA["D"], sc["R"], rows, sc["seg"],
                 seed=0, active_from=sc["active_from"])

    todo = []
    for name, scenario, lam, run in jobs:
        path = os.path.join(raw, "%s__lam%g__%s__run%d.npz" % (scenario, lam, name, run))
        if not os.path.exists(path):
            todo.append((name, scenario, lam, run, path))
    print("%d jobs to run with %d worker processes" % (len(todo), args.workers))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.synthetic, args.encoder)) as ex:
        futs = []
        for name, scenario, lam, run, path in todo:
            futs.append(ex.submit(one_job, name, scenario, lam, run, args.T, path))
        for f in as_completed(futs):
            name, scenario, lam, run, r, acc, secs = f.result()
            done += 1
            print("[%3d/%d] %-10s lam=%-4g %-10s run %d  reward=%.3f  acc=%.3f  %.0fs  "
                  "(%.1f min)" % (done, len(todo), scenario, lam, name, run, r, acc, secs,
                                  (time.time() - t0) / 60), flush=True)
    print("Done. Plot with: python scripts/plot_router.py --tag %s" % tag)


if __name__ == "__main__":
    main()

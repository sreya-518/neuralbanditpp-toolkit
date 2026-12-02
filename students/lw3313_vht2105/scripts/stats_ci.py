"""95% confidence intervals, paired significance tests and per-query overhead for the
main Forest Cover and RouterBench experiments (results/covtype/full, results/router/full).

    python scripts/stats_ci.py > results/stats_ci.txt

Confidence intervals use the t-distribution over runs. Paired tests compare two methods
on the same seeds (same data stream and initialisation), so the run-to-run noise they
share cancels out.
"""
import glob
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COVTYPE_ALGOS = ["Random", "Banditron", "LinUCB", "CTS", "NB1", "NB2", "NB3",
                 "NB1-noIPS", "NB2-noIPS", "NB3-noIPS", "NB2-eq1", "NB3-eq1",
                 "DisCo", "DisCo+eps", "DisCo+S", "DisCo+S-noBonus", "DisCo+S-uniform",
                 "DisCo+S-noDiscount", "DisCo+S+Boot"]
COVTYPE_PAIRS = [("DisCo+S", "NB2-noIPS"), ("DisCo", "NB2-noIPS"), ("DisCo+S", "LinUCB"),
                 ("DisCo+S-noBonus", "DisCo+S"), ("DisCo+S-uniform", "DisCo+S"),
                 ("DisCo+S-noDiscount", "DisCo+S"), ("DisCo+S+Boot", "DisCo+S"),
                 ("DisCo", "DisCo+S"), ("DisCo+eps", "DisCo+S")]
ROUTER_ALGOS = ["Random", "LinUCB", "NB2", "NB2-noIPS", "NB3-eq1", "DisCo", "DisCo-noBonus",
                "DisCo+eps", "DisCo+S", "DisCo+S-noBonus", "DisCo+S-uniform",
                "DisCo+S-noDiscount", "DisCo+S+Boot"]
ROUTER_PAIRS = [("DisCo+S", "LinUCB"), ("DisCo+S", "NB2-noIPS"),
                ("DisCo+S-noBonus", "DisCo+S"), ("DisCo+S-uniform", "DisCo+S"),
                ("DisCo+S-noDiscount", "DisCo+S"), ("DisCo+S+Boot", "DisCo+S"),
                ("DisCo", "DisCo+S"), ("DisCo", "NB2-noIPS")]
SCENARIOS = ["stationary", "price_drop", "degrade", "launch"]
COVTYPE_STEPS = 2_500_000


def ci95(x):
    """Mean and half-width of the 95% t-interval."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def paired(a, b):
    """Paired difference a - b over the runs both have: mean, CI half-width, p-value."""
    runs = sorted(set(a) & set(b))
    d = np.array([a[r] - b[r] for r in runs])
    m, h = ci95(d)
    return m, h, float(stats.ttest_1samp(d, 0.0).pvalue)


def find_results():
    """Locate the folder that holds covtype/full/raw and router/full/raw."""
    for cand in ("results", os.path.join("results", "results")):
        base = os.path.join(ROOT, cand)
        if glob.glob(os.path.join(base, "covtype", "full", "raw", "*.npz")):
            return base
    raise SystemExit("No raw results found. Expected results/covtype/full/raw/*.npz and "
                     "results/router/full/raw/*.npz; run the experiments first "
                     "(see README).")


def load_covtype(base):
    """{(setting, algo): {run: (accuracy on last 100k steps, seconds)}}"""
    out = {}
    for p in glob.glob(os.path.join(base, "covtype", "full", "raw", "*.npz")):
        setting, algo, run = os.path.basename(p)[:-4].split("__")
        d = np.load(p)
        out.setdefault((setting, algo), {})[run] = (float(d["acc_last"]), float(d["secs"]))
    return out


def load_router(base):
    """{(scenario, lam): {algo: {run: dict(rew, secs, T)}}}"""
    out = {}
    for p in glob.glob(os.path.join(base, "router", "full", "raw", "*.npz")):
        scen, lam, algo, run = os.path.basename(p)[:-4].split("__")
        d = np.load(p, allow_pickle=True)
        T = int(d["T"])
        out.setdefault((scen, float(lam[3:])), {}).setdefault(algo, {})[run] = dict(
            rew=d["cum_reward"][-1] / T, secs=float(d["secs"]), T=T)
    return out


def main():
    base = find_results()
    print("results folder:", base)
    cov = load_covtype(base)

    print("\n== Forest Cover: accuracy on the last 100k steps, mean +- 95% CI")
    for setting in ("stationary", "drift"):
        for algo in COVTYPE_ALGOS:
            if (setting, algo) not in cov:
                continue
            v = cov[(setting, algo)]
            m, h = ci95([acc for acc, _ in v.values()])
            print("%-10s %-20s %.4f +- %.4f  (n=%d)" % (setting, algo, m, h, len(v)))

    print("\n== Forest Cover: paired differences (A - B) on shared seeds")
    for setting in ("stationary", "drift"):
        for a, b in COVTYPE_PAIRS:
            if (setting, a) not in cov or (setting, b) not in cov:
                continue
            acc_a = {r: v[0] for r, v in cov[(setting, a)].items()}
            acc_b = {r: v[0] for r, v in cov[(setting, b)].items()}
            m, h, p = paired(acc_a, acc_b)
            print("%-10s %-18s - %-18s %+.4f +- %.4f  p=%.2g" % (setting, a, b, m, h, p))

    print("\n== Forest Cover: time per step (stationary)")
    for algo in ("LinUCB", "CTS", "NB2", "NB2-noIPS", "DisCo", "DisCo+S"):
        if ("stationary", algo) in cov:
            secs = [s for _, s in cov[("stationary", algo)].values()]
            print("%-12s %.3f ms/step" % (algo, np.mean(secs) / COVTYPE_STEPS * 1000))

    rt = load_router(base)
    print("\n== RouterBench (lambda = 1): mean reward per query +- 95% CI")
    for scen in SCENARIOS:
        if (scen, 1.0) not in rt:
            continue
        for algo in ROUTER_ALGOS:
            if algo not in rt[(scen, 1.0)]:
                continue
            v = rt[(scen, 1.0)][algo]
            m, h = ci95([x["rew"] for x in v.values()])
            print("%-11s %-20s %.4f +- %.4f  (n=%d)" % (scen, algo, m, h, len(v)))

    print("\n== RouterBench (lambda = 1): paired differences (A - B) in reward")
    for scen in SCENARIOS:
        if (scen, 1.0) not in rt:
            continue
        cell = rt[(scen, 1.0)]
        for a, b in ROUTER_PAIRS:
            if a not in cell or b not in cell:
                continue
            m, h, p = paired({r: x["rew"] for r, x in cell[a].items()},
                             {r: x["rew"] for r, x in cell[b].items()})
            print("%-11s %-18s - %-18s %+.4f +- %.4f  p=%.2g" % (scen, a, b, m, h, p))

    print("\n== RouterBench routing overhead (stationary, lambda = 1)")
    if ("stationary", 1.0) in rt:
        for algo in ("Random", "LinUCB", "NB2", "NB2-noIPS", "DisCo", "DisCo+S"):
            v = rt[("stationary", 1.0)].get(algo)
            if v:
                m, h = ci95([x["secs"] / x["T"] * 1000 for x in v.values()])
                print("%-12s %.3f +- %.3f ms/query" % (algo, m, h))


if __name__ == "__main__":
    main()

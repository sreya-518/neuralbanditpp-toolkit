"""Summary of any set of RouterBench runs, with 95% CIs and paired tests on shared seeds.

    python scripts/summarize_router.py --tag improve
    python scripts/summarize_router.py --tag improve --ref DisCo+S LinUCB

For every (scenario, lambda, algorithm) it reports mean reward +- 95% CI, accuracy, cost
per query, the share of queries sent to the most expensive model, and how many of the
LLMs received fewer than 0.5% of the queries ("unused"). It then reports paired
differences against each reference algorithm, and the best LinUCB alpha / CTS scale on
the stationary scenario. Output: results/router/<tag>/summary_all.csv (+ printed).
"""
import argparse
import glob
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCEN = ["stationary", "price_drop", "degrade", "launch"]


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1)
                                  / np.sqrt(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="improve")
    ap.add_argument("--ref", nargs="*", default=["DisCo+S", "LinUCB"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "router"))
    args = ap.parse_args()
    base = os.path.join(args.out, args.tag)
    data = {}
    for p in sorted(glob.glob(os.path.join(base, "raw", "*.npz"))):
        scen, lam, algo, run = os.path.basename(p)[:-4].split("__")
        d = np.load(p, allow_pickle=True)
        T = int(d["T"])
        counts = d["counts"].sum(0).astype(float)
        share = counts / counts.sum()
        priciest = int(np.argmax(d["model_cost"]))
        data.setdefault((scen, lam), {}).setdefault(algo, {})[run] = dict(
            rew=d["cum_reward"][-1] / T, acc=d["cum_score"][-1] / T,
            cost=d["cum_cost"][-1] / T, top=share[priciest],
            unused=int(np.sum(share < 0.005)))
    if not data:
        print("No results in", base)
        return

    lines = ["scenario,lambda,algorithm,runs,reward,reward_ci95,accuracy,cost_per_query,"
             "share_to_priciest_model,models_unused"]
    for key in sorted(data, key=lambda k: (SCEN.index(k[0]) if k[0] in SCEN else 9, k[1])):
        for algo in sorted(data[key]):
            recs = list(data[key][algo].values())
            m, h = ci95([r["rew"] for r in recs])
            lines.append("%s,%s,%s,%d,%.4f,%.4f,%.4f,%.6f,%.3f,%.1f" % (
                key[0], key[1][3:], algo, len(recs), m, h,
                np.mean([r["acc"] for r in recs]), np.mean([r["cost"] for r in recs]),
                np.mean([r["top"] for r in recs]),
                np.mean([r["unused"] for r in recs])))
    with open(os.path.join(base, "summary_all.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    for ref in args.ref:
        print("\nPaired difference vs %s (algorithm - %s; mean +- 95%% CI, p):" % (ref, ref))
        for key in sorted(data, key=lambda k: (SCEN.index(k[0]) if k[0] in SCEN else 9)):
            if ref not in data[key]:
                continue
            for algo in sorted(data[key]):
                if algo == ref:
                    continue
                runs = sorted(set(data[key][algo]) & set(data[key][ref]))
                if len(runs) < 2:
                    continue
                x = np.array([data[key][algo][r]["rew"] - data[key][ref][r]["rew"]
                              for r in runs])
                m, h = ci95(x)
                p = stats.ttest_1samp(x, 0.0).pvalue
                print("  %-11s %-22s %+.4f +- %.4f  p=%.2g" % (key[0], algo, m, h, p))

    for fam in ("LinUCB", "CTS"):
        st = [k for k in data if k[0] == "stationary"]
        for key in st:
            cands = {a: np.mean([r["rew"] for r in data[key][a].values()])
                     for a in data[key] if a == fam or a.startswith(fam + "-")}
            if len(cands) > 1:
                best = max(cands, key=cands.get)
                print("\nBest %s setting on stationary (%s): %s (%.4f)"
                      % (fam, key[1], best, cands[best]))


if __name__ == "__main__":
    main()

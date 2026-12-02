"""Per-task (question-answering subset) breakdown of the RouterBench experiments.

    python scripts/run_router.py --scenarios stationary --tag pertask \
        --algos Random LinUCB NB2 NB2-noIPS NB3-eq1 DisCo DisCo-noBonus DisCo+S DisCo+S-noBonus
    python scripts/plot_tasks.py --tag pertask

Writes to results/router/<tag>/:
  per_task.csv           per benchmark: prompts, oracle, best single model, and every
                         router's mean reward with a 95% CI over runs
  task_routing.csv       share of each benchmark's queries sent to each LLM, per router
  fig_task_routing.png   heatmap of those shares for LinUCB, DisCo and DisCo+S
  fig_per_task.png       per-benchmark reward gap to the best single model (overall)
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["Random", "LinUCB", "NB2", "NB2-noIPS", "NB3-eq1", "DisCo", "DisCo-noBonus",
         "DisCo+eps", "DisCo+S", "DisCo+S-noBonus"]
HEAT = ["LinUCB", "DisCo", "DisCo+S"]
BARS = ["LinUCB", "NB2-noIPS", "DisCo", "DisCo+S"]
LABELS = {"DisCo": "DisCo (bonus only)", "DisCo+S": "DisCo+S (ours)",
          "NB2-noIPS": "NB2 (no 1/P)"}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1)
                                  / np.sqrt(len(x)))


def load(raw, scenario, lam):
    out = {}
    for p in sorted(glob.glob(os.path.join(raw, "%s__lam%g__*.npz" % (scenario, lam)))):
        algo = os.path.basename(p)[:-4].split("__")[2]
        d = dict(np.load(p, allow_pickle=True))
        if "task_n" not in d:
            continue  # produced before the per-task fields were added
        out.setdefault(algo, []).append(d)
    return out


def merge_small(data, min_share):
    """Merge benchmarks with less than `min_share` of the queries into one 'Other' row
    (RouterBench has ~20 small Chinese/other tasks under 1% each), so the per-task
    figures and table stay readable. Sums are merged before any ratio is taken."""
    if min_share <= 0:
        return data
    ref = next(iter(data.values()))[0]
    share = ref["task_n"] / ref["task_n"].sum()
    keep = [i for i in range(len(share)) if share[i] >= min_share]
    small = [i for i in range(len(share)) if share[i] < min_share]
    if not small:
        return data
    names = [str(ref["task_names"][i]) for i in keep] + ["Other (%d small tasks)" % len(small)]
    out = {}
    for a, recs in data.items():
        new_recs = []
        for d in recs:
            e = dict(d)
            for key in ("task_n", "task_reward", "task_oracle", "task_score", "task_cost",
                        "task_fixed", "task_counts"):
                v = d[key]
                e[key] = np.concatenate([v[keep], v[small].sum(0, keepdims=True)], 0)
            e["task_names"] = np.array(names)
            new_recs.append(e)
        out[a] = new_recs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pertask")
    ap.add_argument("--scenario", default="stationary")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--min_share", type=float, default=0.01,
                    help="merge benchmarks below this share of queries into 'Other' "
                         "(0 = keep every task)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "router"))
    args = ap.parse_args()
    base = os.path.join(args.out, args.tag)
    data = load(os.path.join(base, "raw"), args.scenario, args.lam)
    if not data:
        print("No per-task results in", base, "- run run_router.py with --tag", args.tag)
        return
    # reference policies, computed on the unmerged benchmarks
    r0 = [d for recs in data.values() for d in recs]
    w0 = r0[0]["task_n"] / r0[0]["task_n"].sum()
    f0 = np.mean([d["task_fixed"] / d["task_n"][:, None] for d in r0], axis=0)
    o0 = np.mean([d["task_oracle"] / d["task_n"] for d in r0], axis=0)
    refs = (float(np.sum(w0 * o0)), float(np.sum(w0 * f0.max(1))),
            float(np.max(np.sum(w0[:, None] * f0, 0))))
    data = merge_small(data, args.min_share)
    algos = [a for a in ORDER if a in data] + sorted(a for a in data if a not in ORDER)
    ref = data[algos[0]][0]
    names = [str(x) for x in ref["task_names"]]
    models = [str(m).split("/")[-1] for m in ref["models"]]
    n = ref["task_n"]
    G = len(names)

    # per-task fixed-model rewards and the oracle are the same in every run with the
    # same number of passes; average them over all records to be safe
    allrec = [d for a in algos for d in data[a]]
    fixed = np.mean([d["task_fixed"] / d["task_n"][:, None] for d in allrec], axis=0)
    oracle = np.mean([d["task_oracle"] / d["task_n"] for d in allrec], axis=0)
    overall_best = int(np.argmax(np.mean([d["task_fixed"].sum(0) / d["task_n"].sum()
                                          for d in allrec], axis=0)))

    head = ["task", "share_of_queries", "oracle_reward", "best_model_for_task",
            "best_model_reward", "overall_best_model_reward(%s)" % models[overall_best]]
    for a in algos:
        head += [a + "_reward", a + "_ci95"]
    lines = [",".join(head)]
    gaps = {a: [] for a in algos}
    for g in range(G):
        bk = int(np.argmax(fixed[g]))
        row = [names[g], "%.3f" % (n[g] / n.sum()), "%.4f" % oracle[g], models[bk],
               "%.4f" % fixed[g, bk], "%.4f" % fixed[g, overall_best]]
        for a in algos:
            vals = [d["task_reward"][g] / d["task_n"][g] for d in data[a]]
            m, h = ci95(vals)
            row += ["%.4f" % m, "%.4f" % h]
            gaps[a].append((m - fixed[g, overall_best], h))
        lines.append(",".join(row))
    lines.append("# references (query-weighted, all benchmarks): per-query oracle %.4f, "
                 "best model per benchmark %.4f, best single model %.4f" % refs)
    with open(os.path.join(base, "per_task.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # routing shares per task
    rl = ["algorithm,task," + ",".join(models)]
    shares = {}
    for a in algos:
        c = np.sum([d["task_counts"] for d in data[a]], axis=0).astype(float)
        s = c / np.maximum(c.sum(1, keepdims=True), 1)
        shares[a] = s
        for g in range(G):
            rl.append("%s,%s,%s" % (a, names[g], ",".join("%.3f" % v for v in s[g])))
    with open(os.path.join(base, "task_routing.csv"), "w") as f:
        f.write("\n".join(rl) + "\n")

    # heatmap: which LLM each router uses for each benchmark (single-hue sequential)
    heat = [a for a in HEAT if a in shares]
    if heat:
        fig, axes = plt.subplots(1, len(heat), figsize=(4.3 * len(heat), 0.38 * G + 1.9),
                                 squeeze=False, sharey=True)
        for i, a in enumerate(heat):
            ax = axes[0, i]
            im = ax.imshow(shares[a], cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=60, ha="right", fontsize=6.5)
            ax.set_yticks(range(G))
            ax.set_yticklabels(names, fontsize=7)
            ax.set_title(LABELS.get(a, a), fontsize=9)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.colorbar(im, ax=axes[0, :].tolist(), shrink=0.8,
                     label="share of the benchmark's queries")
        fig.savefig(os.path.join(base, "fig_task_routing.png"), dpi=200,
                    bbox_inches="tight")
        plt.close(fig)
        print("saved fig_task_routing.png")

    # per-task reward gap to the best single model overall, with 95% CI
    bars = [a for a in BARS if a in gaps]
    if bars:
        fig, ax = plt.subplots(figsize=(max(6.0, 0.75 * G + 2), 3.4))
        w = 0.8 / len(bars)
        x = np.arange(G)
        for j, a in enumerate(bars):
            m = np.array([v[0] for v in gaps[a]])
            h = np.array([v[1] for v in gaps[a]])
            ax.bar(x + (j - (len(bars) - 1) / 2) * w, m, w * 0.92, yerr=h,
                   capsize=1.5, error_kw=dict(lw=0.7), label=LABELS.get(a, a))
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
        ax.set_ylabel("reward − always %s" % models[overall_best], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, frameon=False, ncol=len(bars))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(base, "fig_per_task.png"), dpi=200)
        plt.close(fig)
        print("saved fig_per_task.png")


if __name__ == "__main__":
    main()

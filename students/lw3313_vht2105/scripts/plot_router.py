"""Tables and figures for the RouterBench experiments.

    python scripts/plot_router.py --tag full

Writes to results/router/<tag>/:
  summary.csv          per scenario: mean reward, regret vs oracle, accuracy, cost per query,
                       gap to the best single model in hindsight
  recovery.csv         drift scenarios: reward lost in the 10k steps after the change
  actions.csv          share of queries sent to each model, first and second half
  fig_router_regret.png    cumulative regret per scenario
  fig_cost_quality.png     accuracy vs cost per query (lambda sweep), with single models
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["Random", "LinUCB", "NB2", "NB2-eq1", "NB2-noIPS", "NB3-eq1", "DisCo-noBonus",
         "DisCo", "DisCo+eps", "DisCo+S", "DisCo+S-noBonus", "DisCo+S-uniform",
         "DisCo+S-noDiscount", "DisCo+S+Boot"]
LABELS = {"NB2": "NB2 (Alg. 1, 1/P)", "NB2-eq1": "NB2 (Eq. 1)", "NB3-eq1": "NB3 (Eq. 1)",
          "NB2-noIPS": "NB2 (no 1/P)", "DisCo": "DisCo (disagreement only)",
          "DisCo-noBonus": "DisCo − disagreement bonus",
          "DisCo+eps": "DisCo + ε floor",
          "DisCo+S": "DisCo+S (ours)",
          "DisCo+S-noBonus": "DisCo+S − disagreement", "DisCo+S-uniform": "DisCo+S − Hedge",
          "DisCo+S-noDiscount": "DisCo+S − forgetting", "DisCo+S+Boot": "DisCo+S + bootstrap"}
REGRET_ALGOS = ["Random", "LinUCB", "NB2", "NB2-noIPS", "DisCo", "DisCo+S"]
SCEN = ["stationary", "price_drop", "degrade", "launch"]
POST = 10000  # window after a change used for the recovery metric


def load(raw):
    out = {}
    for path in sorted(glob.glob(os.path.join(raw, "*.npz"))):
        scen, lam, algo, run = os.path.basename(path)[:-4].split("__")
        lam = float(lam[3:])
        d = dict(np.load(path, allow_pickle=True))
        key = (scen, lam)
        if key not in out:
            out[key] = {}
        if algo not in out[key]:
            out[key][algo] = []
        out[key][algo].append(d)
    return out


def change_point(scen, T):
    if scen in ("price_drop", "degrade"):
        return T // 2
    if scen == "launch":
        return T // 3
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "router"))
    args = ap.parse_args()
    base = os.path.join(args.out, args.tag)
    data = load(os.path.join(base, "raw"))
    if not data:
        print("No results in", base)
        return

    lines = ["scenario,lambda,algorithm,runs,reward_mean,reward_std,regret_mean,regret_std,"
             "accuracy,cost_per_query,best_fixed_reward"]
    rec_lines = ["scenario,lambda,algorithm,reward_lost_after_change_mean,"
                 "reward_lost_after_change_std"]
    for (scen, lam) in sorted(data):
        for algo in ORDER:
            if algo not in data[(scen, lam)]:
                continue
            recs = data[(scen, lam)][algo]
            T = int(recs[0]["T"])
            rew = []
            reg = []
            acc = []
            cost = []
            lost = []
            for d in recs:
                rew.append(d["cum_reward"][-1] / T)
                reg.append(d["cum_oracle"][-1] - d["cum_reward"][-1])
                acc.append(d["cum_score"][-1] / T)
                cost.append(d["cum_cost"][-1] / T)
                cp = change_point(scen, T)
                if cp is not None:
                    every = T // len(d["cum_reward"])
                    i0 = cp // every - 1
                    i1 = (cp + POST) // every - 1
                    r_post = d["cum_reward"][i1] - d["cum_reward"][i0]
                    o_post = d["cum_oracle"][i1] - d["cum_oracle"][i0]
                    lost.append(o_post - r_post)
            best_fixed = float(np.nanmax(recs[0]["fixed_mean"]))
            lines.append("%s,%g,%s,%d,%.4f,%.4f,%.0f,%.0f,%.4f,%.6f,%.4f" % (
                scen, lam, algo, len(recs), np.mean(rew), np.std(rew), np.mean(reg),
                np.std(reg), np.mean(acc), np.mean(cost), best_fixed))
            if lost:
                rec_lines.append("%s,%g,%s,%.0f,%.0f" % (scen, lam, algo, np.mean(lost),
                                                         np.std(lost)))
    # share of queries routed to each model, first vs second half of the stream
    act_lines = []
    for (scen, lam) in sorted(data):
        for algo in ORDER:
            if algo not in data[(scen, lam)]:
                continue
            recs = data[(scen, lam)][algo]
            names = []
            for m in recs[0]["models"]:
                names.append(str(m).split("/")[-1])
            if not act_lines:
                act_lines.append("scenario,lambda,algorithm,half," + ",".join(names))
            for h in range(2):
                tot = np.zeros(len(names))
                for d in recs:
                    tot = tot + d["counts"][h]
                share = tot / tot.sum()
                cells = []
                for v in share:
                    cells.append("%.3f" % v)
                act_lines.append("%s,%g,%s,%s,%s" % (scen, lam, algo,
                                 "first" if h == 0 else "second", ",".join(cells)))
    with open(os.path.join(base, "actions.csv"), "w") as f:
        f.write("\n".join(act_lines) + "\n")

    with open(os.path.join(base, "summary.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(base, "recovery.csv"), "w") as f:
        f.write("\n".join(rec_lines) + "\n")
    print("\n".join(lines))
    print("\nRegret in the %d steps after each change (lower = faster adaptation):" % POST)
    print("\n".join(rec_lines))

    # cumulative regret per scenario (main lambda = the most common one)
    lams = sorted(set(k[1] for k in data if k[0] != "stationary"))
    main_lam = lams[0] if lams else sorted(set(k[1] for k in data))[0]
    scen_avail = [s for s in SCEN if (s, main_lam) in data]
    if scen_avail:
        fig, axes = plt.subplots(1, len(scen_avail), figsize=(4.6 * len(scen_avail), 3.8),
                                 squeeze=False)
        for i, scen in enumerate(scen_avail):
            ax = axes[0, i]
            for algo in ORDER:
                if algo not in data[(scen, main_lam)] or algo not in REGRET_ALGOS:
                    continue
                recs = data[(scen, main_lam)][algo]
                T = int(recs[0]["T"])
                n = len(recs[0]["cum_reward"])
                steps = (np.arange(n) + 1) * (T // n)
                regs = np.array([d["cum_oracle"] - d["cum_reward"] for d in recs])
                ax.plot(steps, regs.mean(0), lw=2.4 if algo == "DisCo+S" else 1.3,
                        ls="--" if algo in ("Random", "NB2") else "-",
                        label=LABELS.get(algo, algo))
            cp = change_point(scen, T)
            if cp:
                ax.axvline(cp, color="grey", lw=0.8, ls=":")
            ax.set_title(scen.replace("_", " "))
            ax.set_xlabel("query")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_ylabel("cumulative regret vs. per-query oracle")
                ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(base, "fig_router_regret.png"), dpi=160)
        plt.close(fig)
        print("saved fig_router_regret.png")

    # cost-quality plot from the lambda sweep
    sweep = sorted(k[1] for k in data if k[0] == "stationary")
    if len(sweep) > 1:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        any_rec = data[("stationary", sweep[0])][list(data[("stationary", sweep[0])])[0]][0]
        macc = any_rec["model_acc"]
        mcost = any_rec["model_cost"]
        names = [str(m).split("/")[-1] for m in any_rec["models"]]
        ax.scatter(mcost, macc, c="grey", s=18, zorder=3, label="single models")
        for k in range(len(names)):
            ax.annotate(names[k], (mcost[k], macc[k]), fontsize=6, xytext=(3, 2),
                        textcoords="offset points")
        for algo in ORDER:
            xs = []
            ys = []
            for lam in sweep:
                if algo in data[("stationary", lam)]:
                    recs = data[("stationary", lam)][algo]
                    T = int(recs[0]["T"])
                    xs.append(np.mean([d["cum_cost"][-1] / T for d in recs]))
                    ys.append(np.mean([d["cum_score"][-1] / T for d in recs]))
            if len(xs) > 1:
                ax.plot(xs, ys, "o-", lw=2.2 if algo == "DisCo+S" else 1.2, ms=4,
                        label=LABELS.get(algo, algo))
        ax.set_xscale("log")
        ax.set_xlabel("average cost per query ($, log scale)")
        ax.set_ylabel("accuracy")
        ax.set_title("Cost-quality trade-off (lambda sweep)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(base, "fig_cost_quality.png"), dpi=160)
        plt.close(fig)
        print("saved fig_cost_quality.png")


if __name__ == "__main__":
    main()

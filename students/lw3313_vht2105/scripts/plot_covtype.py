"""Summarise and plot the Forest Cover results.

    python scripts/plot_covtype.py --tag full     # or --tag quick

Writes to results/covtype/<tag>/:
  summary.csv              accuracy on the last 100k steps and final regret (mean, std)
  recovery.csv             steps needed to recover after each drift (drift setting)
  fig_reproduction.png     paper methods: Algorithm 1 vs Eq. (1) reading of NB2/NB3
  fig_ours.png             DisCo vs the strongest baselines
  fig_window_drift.png     accuracy over time (50k-step windows) in the drift setting
  fig_ablation.png         DisCo ablations (if they have been run)

Regret is measured against an always-correct oracle (reward 1 every step); the paper
used a 93%-accurate offline classifier as reference, which subtracts the same straight
line from every curve and does not change the ranking.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAPER_ACC = {"NB2": 0.76, "NB3": 0.73, "CTS": 0.73, "LinUCB": 0.72, "Banditron": 0.57}

FIG_REPRO = ["Random", "Banditron", "LinUCB", "CTS", "NB2", "NB3", "NB2-eq1", "NB3-eq1",
             "NB2-noIPS"]
FIG_OURS = ["LinUCB", "NB2-eq1", "NB3-eq1", "NB2-noIPS", "DisCo", "DisCo+eps", "DisCo+S"]
MAIN = "DisCo+S"  # headline method (drawn thicker)
FIG_ABL = ["NB2-noIPS", "DisCo+S", "DisCo", "DisCo+S-noBonus", "DisCo+S-uniform",
           "DisCo+S-noDiscount", "DisCo+S+Boot"]

LABELS = {
    "NB2": "NB2 (Alg. 1, 1/P)", "NB3": "NB3 (Alg. 1, 1/P)",
    "NB2-eq1": "NB2 (Eq. 1)", "NB3-eq1": "NB3 (Eq. 1)",
    "NB2-noIPS": "NB2 (no 1/P)", "NB3-noIPS": "NB3 (no 1/P)",
    "DisCo": "DisCo (disagreement only)", "DisCo-noBonus": "DisCo − disagreement bonus",
    "DisCo-uniform": "DisCo − Hedge (uniform)", "DisCo-noDiscount": "DisCo − forgetting",
    "DisCo+Boot": "DisCo + bootstrap (original)",
    "DisCo+eps": "DisCo + ε floor", "DisCo+S": "DisCo+S (ours)",
    "DisCo+S-noBonus": "DisCo+S − disagreement", "DisCo+S-uniform": "DisCo+S − Hedge",
    "DisCo+S-noDiscount": "DisCo+S − forgetting", "DisCo+S+Boot": "DisCo+S + bootstrap",
}

WINDOW = 50000      # accuracy window for the over-time plot
RECOVER_FRAC = 0.9  # recovered = window accuracy back to 90% of its pre-drift level


def load(raw_dir):
    """Return {setting: {algo: [records]}}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.npz"))):
        base = os.path.basename(path)[:-4]
        setting, algo, run = base.split("__")
        d = np.load(path)
        curve = d["curve"]
        T = int(d["T"])
        rec = dict(curve=curve, acc=float(d["acc_last"]), secs=float(d["secs"]), T=T,
                   drift_every=int(d["drift_every"]), every=T // len(curve))
        if setting not in out:
            out[setting] = {}
        if algo not in out[setting]:
            out[setting][algo] = []
        out[setting][algo].append(rec)
    return out


def window_acc(rec, window):
    """Accuracy in consecutive windows, from the stored cumulative reward curve."""
    every = rec["every"]
    k = max(1, window // every)
    cum = np.concatenate([[0.0], rec["curve"]])
    idx = np.arange(k, len(cum), k)
    acc = (cum[idx] - cum[idx - k]) / (k * every)
    steps = idx * every
    return steps, acc


def recovery_steps(rec):
    """For each drift: steps until the 5k-bin accuracy (smoothed over 25k) returns to
    RECOVER_FRAC x its level over the 50k steps before the drift. Censored at the next
    drift (returns drift_every if it never recovers)."""
    every = rec["every"]
    de = rec["drift_every"]
    cum = np.concatenate([[0.0], rec["curve"]])
    acc = np.diff(cum) / every                          # per-bin accuracy
    smooth_k = max(1, 25000 // every)
    kernel = np.ones(smooth_k) / smooth_k
    sm = np.convolve(acc, kernel, mode="full")[:len(acc)]  # trailing moving average
    pre_k = max(1, 50000 // every)
    out = []
    for d in range(de, rec["T"], de):
        b = d // every
        pre = acc[b - pre_k:b].mean()
        target = RECOVER_FRAC * pre
        found = de
        for j in range(b + smooth_k, min(b + de // every, len(sm))):
            if sm[j] >= target:
                found = (j + 1) * every - d
                break
        out.append(found)
    return out


def summary(data, base):
    lines = ["setting,algorithm,runs,acc_last100k_mean,acc_last100k_std,paper_acc,"
             "final_regret_mean,final_regret_std,seconds_per_run"]
    for setting in sorted(data):
        for algo in sorted(data[setting]):
            recs = data[setting][algo]
            accs = []
            regs = []
            secs = []
            for r in recs:
                accs.append(r["acc"])
                regs.append(len(r["curve"]) * r["every"] - r["curve"][-1])
                secs.append(r["secs"])
            paper = PAPER_ACC.get(algo, "") if setting == "stationary" else ""
            lines.append("%s,%s,%d,%.4f,%.4f,%s,%.0f,%.0f,%.0f" % (
                setting, algo, len(recs), np.mean(accs), np.std(accs), paper,
                np.mean(regs), np.std(regs), np.mean(secs)))
    with open(os.path.join(base, "summary.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def recovery_table(data, base):
    if "drift" not in data:
        return
    lines = ["algorithm,runs,drifts_per_run,recovery_steps_mean,recovery_steps_median,"
             "never_recovered_frac"]
    for algo in sorted(data["drift"]):
        allr = []
        de = 0
        for r in data["drift"][algo]:
            de = r["drift_every"]
            for v in recovery_steps(r):
                allr.append(v)
        allr = np.array(allr, dtype=float)
        never = float(np.mean(allr >= de))
        n_drifts = len(allr) // max(1, len(data["drift"][algo]))
        lines.append("%s,%d,%d,%.0f,%.0f,%.2f" % (algo, len(data["drift"][algo]), n_drifts,
                                                  allr.mean(), np.median(allr), never))
    with open(os.path.join(base, "recovery.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nRecovery after drift (steps until accuracy is back to %.0f%% of pre-drift):"
          % (100 * RECOVER_FRAC))
    print("\n".join(lines))


def regret_figure(data, algos, path, title):
    settings = []
    for s in ("stationary", "drift"):
        if s in data:
            settings.append(s)
    fig, axes = plt.subplots(1, len(settings), figsize=(6.2 * len(settings), 4.2),
                             squeeze=False)
    drawn = 0
    for i, setting in enumerate(settings):
        ax = axes[0, i]
        for algo in algos:
            if algo not in data[setting]:
                continue
            recs = data[setting][algo]
            n = len(recs[0]["curve"])
            steps = (np.arange(n) + 1) * recs[0]["every"]
            regs = []
            for r in recs:
                regs.append(steps - r["curve"])
            regs = np.array(regs)
            style = "--" if algo in ("Random", "Banditron", "NB2", "NB3") else "-"
            width = 2.4 if algo == MAIN else 1.4
            ax.plot(steps, regs.mean(0), style, lw=width, label=LABELS.get(algo, algo))
            ax.fill_between(steps, np.percentile(regs, 5, axis=0),
                            np.percentile(regs, 95, axis=0), alpha=0.15)
            drawn += 1
        first = data[setting][list(data[setting])[0]][0]
        if first["drift_every"] > 0:
            for x in range(first["drift_every"], first["T"], first["drift_every"]):
                ax.axvline(x, color="grey", lw=0.6, ls=":")
        ax.set_title("%s — %s" % (title, setting))
        ax.set_xlabel("time step")
        ax.set_ylabel("cumulative regret")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    if drawn:
        fig.savefig(path, dpi=160)
        print("saved", path)
    plt.close(fig)


def window_figure(data, algos, path):
    if "drift" not in data:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    for algo in algos:
        if algo not in data["drift"]:
            continue
        accs = []
        steps = None
        for r in data["drift"][algo]:
            steps, a = window_acc(r, WINDOW)
            accs.append(a)
        accs = np.array(accs)
        width = 2.4 if algo == MAIN else 1.3
        ax.plot(steps, accs.mean(0), lw=width, label=LABELS.get(algo, algo))
    first = data["drift"][list(data["drift"])[0]][0]
    for x in range(first["drift_every"], first["T"], first["drift_every"]):
        ax.axvline(x, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("time step")
    ax.set_ylabel("accuracy over %dk-step window" % (WINDOW // 1000))
    ax.set_title("Forest Cover Type with class rotation every %dk steps"
                 % (first["drift_every"] // 1000))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "covtype"))
    args = ap.parse_args()
    base = os.path.join(args.out, args.tag)
    data = load(os.path.join(base, "raw"))
    if not data:
        print("No results in", base)
        return
    summary(data, base)
    recovery_table(data, base)
    regret_figure(data, FIG_REPRO, os.path.join(base, "fig_reproduction.png"),
                  "Reproduction")
    regret_figure(data, FIG_OURS, os.path.join(base, "fig_ours.png"), "DisCo vs. baselines")
    window_figure(data, ["LinUCB", "Banditron", "NB2-eq1", "NB2-noIPS", "DisCo+S"],
                  os.path.join(base, "fig_window_drift.png"))
    has_abl = False
    for s in data:
        for a in data[s]:
            if a.startswith("DisCo-"):
                has_abl = True
    if has_abl:
        regret_figure(data, FIG_ABL, os.path.join(base, "fig_ablation.png"), "Ablation")


if __name__ == "__main__":
    main()

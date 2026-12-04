"""Step-1 diagnosis of slow post-drift recovery (uses results of experiments/diag_oracle.yaml).

Usage:  python scripts/diagnose.py [--exp diag_oracle]
Outputs: results/summary/diag_oracle.md, results/figures/diag_*.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nbandit.data import PROJECT_ROOT
from nbandit.metrics import REFERENCE_ACCURACY, drift_summary
from nbandit.runner import RESULTS_DIR, load_results

SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
LOG_EVERY = 5000


def style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})


def committee_lockin(exp):
    """For NB2: compare the algorithm, EXP3's pre-drift favorite, and the best single model after each drift."""
    R, runs = load_results(exp, "NB2")
    drifts = runs[0]["drift_points"].tolist()
    models = runs[0]["models"]
    rows, curves = [], []
    for r, run in zip(R, runs):
        P = run["exp3_probs"][:, 0, :]  # (n_log, M), probabilities at the start of each window
        acc = run["model_acc"]  # (n_log, M), per-model greedy accuracy in each window
        algo = r[: len(acc) * LOG_EVERY].reshape(-1, LOG_EVERY).mean(1)
        for d in drifts:
            i = d // LOG_EVERY
            fav = int(np.argmax(P[i - 1]))
            fav_p = float(P[i - 1, fav])
            # steps until EXP3's most likely model is no longer the pre-drift favorite
            later = np.nonzero(np.argmax(P[i:i + 100], axis=1) != fav)[0]
            switch = float(later[0] * LOG_EVERY) if len(later) else np.nan
            # best single model over the first 100k post-drift steps (by its own greedy accuracy)
            post = acc[i:i + 20]
            best = int(np.argmax(post.mean(0)))
            rows.append({
                "fav": fav, "fav_p": fav_p, "switch": switch, "best_post": best,
                "fav_post_acc": float(post[:, fav].mean()), "best_post_acc": float(post[:, best].mean()),
                "algo_post_acc": float(algo[i:i + 20].mean()),
                "fav_p_50k": float(P[i + 10, fav]), "fav_p_100k": float(P[i + 20, fav]),
            })
            sl = slice(i - 10, i + 60)
            curves.append((algo[sl], acc[sl, fav], acc[sl].max(1), P[sl, fav]))
    return rows, curves, models


def plasticity(exp):
    R, runs = load_results(exp, "NB2")
    models = runs[0]["models"]
    sat = np.stack([r["saturation"] for r in runs])  # (seeds, n_log, M)
    w1 = np.stack([r["w1_mean_abs"] for r in runs])
    w2 = np.stack([r["w2_mean_abs"] for r in runs])
    P = np.stack([r["exp3_probs"][:, 0, :] for r in runs])
    return models, sat, w1, w2, P


def oracle_table(exp):
    labels = sorted(p.name for p in (RESULTS_DIR / exp).iterdir() if p.is_dir())
    labels = sorted(labels, key=lambda l: (not l.startswith("NB2"), l != "NB2", l != "NB3", l))
    out = {}
    for lab in labels:
        R, runs = load_results(exp, lab)
        drifts = runs[0]["drift_points"].tolist()
        T = R.shape[1]
        gaps = np.diff(drifts + [T])
        per = [drift_summary(r, drifts) for r in R]
        rec = np.array([[p[i]["recovery_steps"] for i in range(len(drifts))] for p in per])
        cens = np.where(np.isnan(rec), gaps[None, :], rec)
        loss = np.array([[p[i]["post_drift_loss"] for i in range(len(drifts))] for p in per])
        pre = np.array([[p[i]["pre_acc"] for i in range(len(drifts))] for p in per])
        # mean accuracy around drifts: -50k .. +300k, over all drift events
        win = np.stack([r[d - 50_000:d + 300_000] for r in R for d in drifts]).astype(np.float32)
        out[lab] = {
            "recovered": float(np.mean(~np.isnan(rec))), "cens_median": float(np.median(cens)),
            "cens_median_per_drift": [float(np.median(cens[:, i])) for i in range(len(drifts))],
            "loss": float(loss.mean()), "loss_ci": float(1.96 * loss.mean(1).std(ddof=1) / np.sqrt(len(R))),
            "pre_acc": float(pre.mean()),
            "acc100k": float(R[:, -100_000:].mean()), "regret": float((REFERENCE_ACCURACY * T - R.sum(1)).mean()),
            "around": win.reshape(win.shape[0], -1, 5000).mean(2).mean(0),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="diag_oracle")
    exp = ap.parse_args().exp
    style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    md = [f"# Step-1 diagnosis: slow post-drift recovery ({exp})", ""]

    # ---------------- 1. committee lock-in
    rows, curves, models = committee_lockin(exp)
    name = lambda m: f"C={int(models[m][0])}, λ={models[m][1]:g}"
    sw = np.array([r["switch"] for r in rows])
    md += ["## 1. Committee lock-in (NB2, 4 drifts x 10 seeds = 40 drift events)", "",
           f"- EXP3's probability on its pre-drift favorite model, just before the drift: "
           f"mean {np.mean([r['fav_p'] for r in rows]):.2f}; 50k steps after: "
           f"{np.mean([r['fav_p_50k'] for r in rows]):.2f}; 100k steps after: "
           f"{np.mean([r['fav_p_100k'] for r in rows]):.2f}.",
           f"- Steps until EXP3's top model changes after the drift: median "
           f"{np.nanmedian(sw):,.0f}; never within 500k in {int(np.isnan(sw).sum())}/40 events.",
           f"- The best single model over the first 100k post-drift steps differs from the pre-drift favorite in "
           f"{sum(r['best_post'] != r['fav'] for r in rows)}/40 events.",
           f"- First 100k post-drift steps, mean accuracy: algorithm {100*np.mean([r['algo_post_acc'] for r in rows]):.1f}%, "
           f"pre-drift favorite (its own greedy choice) {100*np.mean([r['fav_post_acc'] for r in rows]):.1f}%, "
           f"best single model in hindsight {100*np.mean([r['best_post_acc'] for r in rows]):.1f}%.",
           "", "Pre-drift favorites (count over 40 events): " + ", ".join(
               f"{name(m)}: {c}" for m, c in zip(*np.unique([r['fav'] for r in rows], return_counts=True))),
           "Best post-drift models: " + ", ".join(
               f"{name(m)}: {c}" for m, c in zip(*np.unique([r['best_post'] for r in rows], return_counts=True))),
           ""]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.3), dpi=200)
    x = (np.arange(-10, 60) * LOG_EVERY) / 1000
    c = np.array([cv[0] for cv in curves]).mean(0), np.array([cv[1] for cv in curves]).mean(0), \
        np.array([cv[2] for cv in curves]).mean(0), np.array([cv[3] for cv in curves]).mean(0)
    for y, lab, col in [(c[0], "NB2 (actual)", PALETTE[1]), (c[1], "pre-drift favorite model", PALETTE[0]),
                        (c[2], "best model in each window", PALETTE[2])]:
        ax.plot(x, 100 * y, color=col, lw=1.6, label=lab)
    ax.axvline(0, color="#b5b4ae", lw=0.8, ls="--")
    ax.set_xlabel("steps since drift (thousands)"); ax.set_ylabel("accuracy per 5k window (%)")
    ax.set_title("accuracy around a drift (mean of 40 events)", fontsize=9, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7.5); ax.grid(axis="y", color=GRID, lw=0.6)
    ax2.plot(x, c[3], color=PALETTE[0], lw=1.6)
    ax2.axvline(0, color="#b5b4ae", lw=0.8, ls="--")
    ax2.set_xlabel("steps since drift (thousands)"); ax2.set_ylabel("EXP3 probability")
    ax2.set_title("EXP3 probability of the pre-drift favorite", fontsize=9, loc="left", color=INK)
    ax2.set_ylim(0, 1); ax2.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout(); fig.savefig(FIG_DIR / "diag_committee_lockin.png"); plt.close(fig)

    # ---------------- 2. plasticity
    models, sat, w1, w2, P = plasticity(exp)
    t_idx = [d // LOG_EVERY - 1 for d in (500_000, 1_000_000, 1_500_000, 2_000_000)] + [sat.shape[1] - 1]
    md += ["## 2. Plasticity (NB2): saturated hidden units and weight size, just before each drift and at the end",
           "", "Saturated = a(1-a) < 0.01, i.e. |pre-activation| > ~4.6: the unit's gradient is < 4% of its maximum.",
           "", "| model | EXP3 prob. (end) | saturated share @0.5M / 1.0M / 1.5M / 2.0M / end | mean abs W1 | mean abs W2 |",
           "|---|---|---|---|---|"]
    order = np.argsort(-P[:, -1, :].mean(0))
    for m in order:
        md.append(f"| {name(m)} | {P[:, -1, m].mean():.2f} | " +
                  " / ".join(f"{100 * sat[:, i, m].mean():.0f}%" for i in t_idx) +
                  " | " + " / ".join(f"{w1[:, i, m].mean():.2f}" for i in t_idx[::2]) +
                  " | " + " / ".join(f"{w2[:, i, m].mean():.2f}" for i in t_idx[::2]) + " |")
    md += ["", "(W1/W2 columns show the values at 0.5M / 1.5M / end.)", ""]
    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=200)
    xx = np.arange(sat.shape[1]) * LOG_EVERY / 1e6
    for j, m in enumerate(order[:5]):
        ax.plot(xx, 100 * sat[:, :, m].mean(0), color=PALETTE[j], lw=1.4, label=name(m))
    for d in (0.5, 1.0, 1.5, 2.0):
        ax.axvline(d, color="#b5b4ae", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("iterations (millions)"); ax.set_ylabel("saturated hidden units (%)")
    ax.set_title("NB2: hidden-unit saturation, 5 models with highest final EXP3 weight", fontsize=9, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7.5); ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout(); fig.savefig(FIG_DIR / "diag_saturation.png"); plt.close(fig)

    # ---------------- 3. oracle interventions
    tab = oracle_table(exp)
    md += ["## 3. Oracle interventions (triggered exactly at the true drift points)", "",
           "Same protocol and metrics as docs/baselines.md (10 seeds, 4 drifts). Lower recovery/loss is better.", "",
           "| variant | recovered | censored median recovery | per drift (0.5M / 1M / 1.5M / 2M) | "
           "post-drift loss, first 100k (± CI) | pre-drift acc. | acc. last 100k | final regret |",
           "|---|---|---|---|---|---|---|---|"]
    for lab, v in tab.items():
        md.append(f"| {lab} | {v['recovered']:.0%} | {v['cens_median']:,.0f} | "
                  + " / ".join(f"{x / 1000:,.0f}k" for x in v["cens_median_per_drift"])
                  + f" | {v['loss']:,.0f} ± {v['loss_ci']:,.0f} | {100 * v['pre_acc']:.1f} | {100 * v['acc100k']:.1f} | "
                    f"{v['regret']:,.0f} |")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    xs = (np.arange(-10, 60) * 5000 + 2500) / 1000
    nb2 = [l for l in tab if l.startswith("NB2")]
    for j, lab in enumerate(nb2):
        ax.plot(xs, 100 * tab[lab]["around"], color=PALETTE[j % len(PALETTE)], lw=1.8 if lab == "NB2" else 1.3,
                label=lab)
    ax.axvline(0, color="#b5b4ae", lw=0.8, ls="--")
    ax.set_xlabel("steps since drift (thousands)"); ax.set_ylabel("accuracy per 5k window (%)")
    ax.set_title("NB2 oracle interventions: accuracy around a drift (mean of 40 events)", fontsize=9, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right"); ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout(); fig.savefig(FIG_DIR / "diag_oracle_around_drift.png"); plt.close(fig)

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARY_DIR / f"{exp}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

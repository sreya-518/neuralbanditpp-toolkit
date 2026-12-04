"""Summarize experiment results: tables (JSON + Markdown) and Figure-1-style plots.

Usage:  python scripts/analyze.py stationary nonstationary [--labels NB1 NB2 ...]
Outputs: results/summary/<experiment>.{json,md}, results/figures/<experiment>_{regret,accuracy}.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from nbandit.data import PROJECT_ROOT
from nbandit.detectors import score_alarms
from nbandit.metrics import REFERENCE_ACCURACY, drift_summary
from nbandit.runner import RESULTS_DIR, load_results

SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

# categorical slots (fixed order, from the dataviz reference palette, light mode)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDER = ["NB1", "NB2", "NB3", "Banditron", "LinUCB", "CTS"]
COLOR = {lab: PALETTE[i] for i, lab in enumerate(ORDER)}

# Paper, Section 5: accuracy on the last 100k predictions (stationary)
PAPER_STATIONARY_ACC = {"Banditron": 0.57, "LinUCB": 0.72, "CTS": 0.73, "NB3": 0.73, "NB2": 0.76}

WINDOW, TOL, HORIZON = 10_000, 0.02, 100_000  # fixed before looking at results (see docs/baselines.md)


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def fmt(m, h, pct=False, digits=1):
    if np.isnan(m):
        return "n/a"
    if pct:
        return f"{100 * m:.{digits}f} ± {100 * h:.{digits}f}" if not np.isnan(h) else f"{100 * m:.{digits}f}"
    return f"{m:,.0f} ± {h:,.0f}" if not np.isnan(h) else f"{m:,.0f}"


def available_labels(name):
    d = RESULTS_DIR / name
    labs = [p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith("_")] if d.exists() else []
    return [l for l in ORDER if l in labs] + sorted(l for l in labs if l not in ORDER)


def lab_uses_detector(run):
    return '"relearn_at": "detector"' in str(run["meta"])


def summarize(name, labels):
    out = {"experiment": name, "reference_accuracy": REFERENCE_ACCURACY,
           "recovery_metric": {"window": WINDOW, "tol": TOL, "horizon": HORIZON}, "algorithms": {}}
    curves = {}
    for lab in labels:
        R, runs = load_results(name, lab)
        T = R.shape[1]
        drifts = runs[0]["drift_points"].tolist()
        acc100 = R[:, -100_000:].mean(1)
        regret = REFERENCE_ACCURACY * T - R.sum(1)
        entry = {
            "n_seeds": int(R.shape[0]), "T": int(T),
            "acc_last100k": mean_ci(acc100), "acc_overall": mean_ci(R.mean(1)),
            "final_regret": mean_ci(regret),
            "runtime_sec": mean_ci([float(r["runtime_sec"]) for r in runs]),
        }
        if "alarms" in runs[0] and lab_uses_detector(runs[0]):
            transition = json.loads(str(runs[0]["meta"]))["stream"].get("transition", 0)
            sc = [score_alarms(r["alarms"], drifts, T, match_window=100_000 + transition) for r in runs]
            dl = [d for x in sc for d in x["delays"] if d is not None]
            entry["detector"] = {
                "alarms_per_run": float(np.mean([len(r["alarms"]) for r in runs])),
                "false_alarms_total": int(sum(x["false_alarms"] for x in sc)),
                "missed_total": int(sum(x["missed"] for x in sc)),
                "mean_delay": float(np.mean(dl)) if dl else float("nan"),
            }
        if drifts:
            per = [drift_summary(r, drifts, WINDOW, TOL, HORIZON) for r in R]
            entry["drifts"] = []
            for i, d in enumerate(drifts):
                rec = np.array([p[i]["recovery_steps"] for p in per])
                entry["drifts"].append({
                    "drift": d,
                    "pre_acc": mean_ci([p[i]["pre_acc"] for p in per]),
                    "first_window_acc": mean_ci([p[i]["first_window_acc"] for p in per]),
                    "recovery_steps": mean_ci(rec),
                    "recovery_median": float(np.nanmedian(rec)) if np.any(~np.isnan(rec)) else float("nan"),
                    "n_not_recovered": int(np.isnan(rec).sum()),
                    "post_drift_loss": mean_ci([p[i]["post_drift_loss"] for p in per]),
                })
            allrec = np.array([p[i]["recovery_steps"] for p in per for i in range(len(drifts))])
            entry["recovery_all_drifts"] = mean_ci(allrec)
            entry["recovery_all_median"] = float(np.nanmedian(allrec)) if np.any(~np.isnan(allrec)) else float("nan")
            entry["recovery_range"] = [float(np.nanmin(allrec)), float(np.nanmax(allrec))] if np.any(~np.isnan(allrec)) else None
            entry["n_not_recovered"] = int(np.isnan(allrec).sum())
            # censored view: a drift with no recovery before the next drift counts as (steps to next drift)
            gaps = np.diff(drifts + [T])
            cens = np.array([[p[i]["recovery_steps"] if not np.isnan(p[i]["recovery_steps"]) else gaps[i]
                              for i in range(len(drifts))] for p in per])
            entry["recovery_censored_median"] = float(np.median(cens))
            entry["recovery_censored_median_per_drift"] = [float(np.median(cens[:, i])) for i in range(len(drifts))]
            entry["share_recovered"] = float(np.mean(~np.isnan(allrec)))
        out["algorithms"][lab] = entry
        step = 5000
        idx = np.arange(step, T + 1, step)
        reg = REFERENCE_ACCURACY * idx[None, :] - np.cumsum(R, axis=1, dtype=np.int64)[:, idx - 1]
        c = np.concatenate([np.zeros((R.shape[0], 1)), np.cumsum(R, axis=1, dtype=np.int64)], axis=1)
        ends = np.arange(WINDOW, T + 1, step)
        racc = (c[:, ends] - c[:, ends - WINDOW]) / WINDOW
        curves[lab] = (idx, reg, ends, racc, drifts)
    return out, curves


def write_markdown(summary, path):
    algs = summary["algorithms"]
    lines = [f"# Results: {summary['experiment']}", "",
             f"Mean ± 95% CI over seeds. Regret is measured against the {summary['reference_accuracy']:.0%} offline reference.", ""]
    has_drift = any("drifts" in a for a in algs.values())
    lines += ["| Algorithm | seeds | Acc. last 100k (%) | Paper (%) | Final cum. regret | Runtime (s) |",
              "|---|---|---|---|---|---|"]
    for lab, a in algs.items():
        paper = PAPER_STATIONARY_ACC.get(lab) if not has_drift else None
        lines.append(f"| {lab} | {a['n_seeds']} | {fmt(*a['acc_last100k'], pct=True)} | "
                     f"{'' if paper is None else f'{100 * paper:.0f}'} | {fmt(*a['final_regret'])} | "
                     f"{a['runtime_sec'][0]:.0f} |")
    if has_drift:
        rm = summary["recovery_metric"]
        lines += ["", f"## Recovery after drift (window {rm['window']:,}, tol {rm['tol']}, "
                      f"post-drift loss horizon {rm['horizon']:,})", "",
                  "Paper: model-selection algorithms (NB2/NB3) need 75,000-350,000 iterations to stabilize; "
                  "Banditron re-converges near instantly; LinUCB/CTS can't deal with non-stationarity.", "",
                  "Mean/median/min-max are over drifts where the algorithm recovered before the next drift; the "
                  "censored median counts a non-recovery as the full 500k gap, and is the fairer summary.", "",
                  "| Algorithm | recovered | censored median | mean ± CI (recovered only) | median (recovered) | "
                  "min-max (recovered) | post-drift loss (first 100k) |", "|---|---|---|---|---|---|---|"]
        for lab, a in algs.items():
            loss = mean_ci([d["post_drift_loss"][0] for d in a["drifts"]])
            rr = a["recovery_range"]
            lines.append(f"| {lab} | {a['share_recovered']:.0%} | {a['recovery_censored_median']:,.0f} | "
                         f"{fmt(*a['recovery_all_drifts'])} | {a['recovery_all_median']:,.0f} | "
                         f"{'n/a' if rr is None else f'{rr[0]:,.0f}-{rr[1]:,.0f}'} | {loss[0]:,.0f} |")
        lines += ["", "### Per drift", "", "| Algorithm | drift at | pre-drift acc (%) | first-10k acc (%) | "
                  "recovery steps | not recovered |", "|---|---|---|---|---|---|"]
        for lab, a in algs.items():
            for d in a.get("drifts", []):
                lines.append(f"| {lab} | {d['drift']:,} | {fmt(*d['pre_acc'], pct=True)} | "
                             f"{fmt(*d['first_window_acc'], pct=True)} | {fmt(*d['recovery_steps'])} | "
                             f"{d['n_not_recovered']} |")
    det = {lab: a["detector"] for lab, a in algs.items() if "detector" in a}
    if det:
        lines += ["", "## Drift detector", "",
                  "| Algorithm | alarms per run | false alarms (total) | missed drifts (total) | mean delay (steps) |",
                  "|---|---|---|---|---|"]
        for lab, d in det.items():
            md = "n/a" if np.isnan(d["mean_delay"]) else f"{d['mean_delay']:,.0f}"
            lines.append(f"| {lab} | {d['alarms_per_run']:.1f} | {d['false_alarms_total']} | {d['missed_total']} | {md} |")
    path.write_text("\n".join(lines) + "\n")


def spread_labels(ys, gap):
    """Positions for end labels: keep each label at its line's value unless labels would overlap; overlapping
    labels form a group centered on the mean of their lines' values. Returns positions in sorted-y order."""
    groups = [[y] for y in sorted(ys)]  # each group: original y values
    def pos(g):
        c = sum(g) / len(g)
        return [c + (i - (len(g) - 1) / 2) * gap for i in range(len(g))]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups) - 1):
            if pos(groups[i])[-1] + gap > pos(groups[i + 1])[0]:
                groups[i:i + 2] = [groups[i] + groups[i + 1]]
                merged = True
                break
    return [p for g in groups for p in pos(g)]


def plot(name, curves):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    for kind in ("regret", "accuracy"):
        fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=200)
        ends_y = []
        for lab, (idx, reg, ends, racc, drifts) in curves.items():
            x, Y = (idx, reg) if kind == "regret" else (ends, 100 * racc)
            m = Y.mean(0)
            h = stats.t.ppf(0.975, max(len(Y) - 1, 1)) * Y.std(0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else 0 * m
            col = COLOR.get(lab, PALETTE[list(curves).index(lab) % len(PALETTE)])
            ax.plot(x / 1e6, m, color=col, lw=1.6, label=lab)
            ax.fill_between(x / 1e6, m - h, m + h, color=col, alpha=0.18, lw=0)
            ends_y.append([m[-1], lab, x[-1]])
        # direct end labels, nudged apart so they never overlap
        lo, hi = ax.get_ylim()
        for e, yv in zip(sorted(ends_y, key=lambda e: e[0]), spread_labels([e[0] for e in ends_y], 0.045 * (hi - lo))):
            e[0] = yv
        for yv, lab, xv in ends_y:
            ax.annotate(lab, (xv / 1e6, yv), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color="#0b0b0b")
        for d in next(iter(curves.values()))[4]:
            ax.axvline(d / 1e6, color="#b5b4ae", lw=0.8, ls="--", zorder=0)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_xlabel("iterations (millions)")
        ax.set_ylabel("cumulative regret (vs 93% reference)" if kind == "regret" else "accuracy, trailing 10k window (%)")
        ax.set_title(f"{name}: {'cumulative regret' if kind == 'regret' else 'rolling accuracy'} (mean ± 95% CI, 10 seeds)",
                     fontsize=9, color="#0b0b0b", loc="left")
        ax.legend(frameon=False, fontsize=7.5, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        ax.margins(x=0.0)
        ax.set_xlim(0, next(iter(curves.values()))[0][-1] / 1e6 * 1.12)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}_{kind}.png")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="+")
    p.add_argument("--labels", nargs="*", default=None)
    args = p.parse_args()
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.experiments:
        labels = args.labels or available_labels(name)
        summary, curves = summarize(name, labels)
        (SUMMARY_DIR / f"{name}.json").write_text(json.dumps(summary, indent=2))
        write_markdown(summary, SUMMARY_DIR / f"{name}.md")
        plot(name, curves)
        print((SUMMARY_DIR / f"{name}.md").read_text())


if __name__ == "__main__":
    main()

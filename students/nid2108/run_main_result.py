"""One command that reproduces the main result: NB2 vs NB2 + drift-triggered re-learning.

Usage (from this folder):
    python run_main_result.py                     # NB2 only: 80 runs, about 10 min on 14 cores
    python run_main_result.py --models NB1 NB2 NB3   # all three NeuralBandit variants
    python run_main_result.py --workers 4         # limit the number of parallel processes

What it does:
  1. Downloads UCI Forest Cover Type (checksum-verified) and builds the 94 binary features (first run only).
  2. Runs each model with and without the add-on on the paper's drift stream (circular class swap every 500k steps)
     and on the same stream without drift, for test seeds 0-19 and 2.5M steps (configs: experiments/test_abrupt.yaml,
     experiments/test_stationary.yaml). Finished runs are skipped on a re-run.
  3. Prints mean +- std over the 20 seeds and paired t-test p-values, and writes
     results/summary/main_result.md and results/figures/main_result_regret.png.

The numbers match results/summary/final_report.md exactly: every run is deterministic given its seed.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))  # works without `pip install -e .`
os.environ["PYTHONPATH"] = str(HERE / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from nbandit.data import load_covtype  # noqa: E402
from nbandit.metrics import drift_summary  # noqa: E402
from nbandit.runner import load_config, load_results, run_experiment  # noqa: E402

T = 2_500_000
REF = 0.93


def run(models, workers):
    load_covtype()  # download and preprocess once; cached in data/processed/
    labels = [m for base in models for m in (base, base + "+addon")]
    for name in ("test_stationary", "test_abrupt"):
        cfg = load_config(HERE / "experiments" / f"{name}.yaml")
        cfg["algos"] = [a for a in cfg["algos"] if a["label"] in labels]
        run_experiment(cfg, workers=workers)


def per_seed(label, base):
    R, runs = load_results("test_abrupt", label)
    R0, _ = load_results("test_stationary", label)
    drifts = runs[0]["drift_points"].tolist()
    gaps = np.diff(drifts + [T])
    regret = (REF - R).sum(1)
    rec, loss = [], []
    for r in R:
        ds = drift_summary(r, drifts)
        rec.append(np.median([d["recovery_steps"] if not np.isnan(d["recovery_steps"]) else g for d, g in zip(ds, gaps)]))
        loss.append(np.mean([d["post_drift_loss"] for d in ds]))
    nodrift = (REF - load_results("test_stationary", base)[0]).sum(1)
    return {
        "Final cumulative regret": regret,
        "Cost of drift (regret above the no-drift run)": regret - nodrift,
        "Recovery time after a drift (steps, median)": np.array(rec),
        "Reward lost in the 100k steps after a drift": np.array(loss),
        "Final accuracy (last 100k steps, %)": 100 * R[:, -100_000:].mean(1),
        "No-drift final accuracy (%)": 100 * R0[:, -100_000:].mean(1),
    }


def report(models):
    lines = ["# Main result: abrupt drift stream, test seeds 0-19 (mean ± std over 20 seeds)", ""]
    for base in models:
        a, b = per_seed(base, base), per_seed(base + "+addon", base)
        lines += [f"## {base} vs {base} + re-learning", "",
                  f"| Metric | {base} | {base} + re-learning | Change | Paired p |", "|---|---|---|---|---|"]
        for k in a:
            x, y = a[k], b[k]
            p = stats.ttest_rel(y, x).pvalue if not np.array_equal(x, y) else float("nan")
            fmt = "{:.1f}" if "%" in k else "{:,.0f}"
            cell = lambda v: f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}"  # noqa: E731
            change = f"{100 * (y.mean() - x.mean()) / x.mean():+.0f}%" if "%" not in k else f"{y.mean() - x.mean():+.1f} pts"
            lines.append(f"| {k} | {cell(x)} | {cell(y)} | {change} | {'<0.001' if p < 0.001 else f'{p:.3f}'} |")
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    out = HERE / "results" / "summary" / "main_result.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    plot(models)
    print(f"wrote {out} and results/figures/main_result_regret.png")


def plot(models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"NB1": "#7a5cc7", "NB2": "#eb6834", "NB3": "#d4a017"}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for d in (500_000, 1_000_000, 1_500_000, 2_000_000):
        ax.axvline(d / 1e6, color="#9a9a9a", lw=0.6, ls=":")
    for base in models:
        for lab, ls, name in ((base, "--", base), (base + "+addon", "-", base + " + re-learning")):
            R, _ = load_results("test_abrupt", lab)
            reg = (REF - R).cumsum(1)[:, ::5000]
            x = np.arange(reg.shape[1]) * 5000 / 1e6
            m, s = reg.mean(0), reg.std(0, ddof=1)
            ax.plot(x, m, ls=ls, color=colors[base], label=name)
            ax.fill_between(x, m - s, m + s, color=colors[base], alpha=0.15, lw=0)
    ax.set_xlabel("Time step (millions); dotted lines = drifts")
    ax.set_ylabel("Cumulative regret (vs 93% reference)")
    ax.set_title("Abrupt drift stream: mean ± std over 20 seeds", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = HERE / "results" / "figures" / "main_result_regret.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["NB2"], choices=["NB1", "NB2", "NB3"])
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    run(args.models, args.workers)
    report(args.models)

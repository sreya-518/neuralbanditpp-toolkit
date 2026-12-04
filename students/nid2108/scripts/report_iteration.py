"""Iteration scorecard: the success metrics for the re-learning method, for every variant of an experiment.

Metrics (all relative to the original NB2 on the same seeds):
  * post-drift loss      reward lost in the first 100k steps after each drift ("wasted budget"), lower is better
  * cost of drift        total regret on the drifting stream minus NB2's regret on the same seeds without drift
  * accuracy gap closed  (variant - NB2) / (NB2 without drift - NB2) on final (last-100k) accuracy
  * recovery time        censored median steps to get back within 2 points of pre-drift accuracy
  * final accuracy       last 100k steps
  * false alarms         detector alarms not within 100k steps after a true drift

Usage:  python scripts/report_iteration.py val_nonstationary val_stationary [--only LABEL ...]
Writes: results/summary/<drift_exp>_scorecard.md
"""

import argparse
import json

import numpy as np

from nbandit.data import PROJECT_ROOT

SUMMARY = PROJECT_ROOT / "results" / "summary"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drift_exp")
    ap.add_argument("nodrift_exp")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    ns = json.loads((SUMMARY / f"{args.drift_exp}.json").read_text())["algorithms"]
    st = json.loads((SUMMARY / f"{args.nodrift_exp}.json").read_text())["algorithms"]

    base = ns["NB2"]
    st_regret = st["NB2"]["final_regret"][0]
    st_acc = st["NB2"]["acc_last100k"][0]
    base_loss = np.mean([d["post_drift_loss"][0] for d in base["drifts"]])
    base_cost = base["final_regret"][0] - st_regret
    base_acc = base["acc_last100k"][0]

    labels = args.only or list(ns)
    md = [f"# Scorecard: {args.drift_exp} (no-drift reference: {args.nodrift_exp})", "",
          f"NB2 without drift on the same seeds: final accuracy {100 * st_acc:.1f}%, regret {st_regret:,.0f}. "
          "Changes are relative to the original NB2 on the drifting stream.", "",
          "| Variant | Post-drift loss (first 100k) | Cost of drift (regret above no-drift) | "
          "Accuracy gap closed | Recovery (censored median) | Final accuracy | False alarms |",
          "|---|---|---|---|---|---|---|"]
    for lab in labels:
        a = ns[lab]
        loss = np.mean([d["post_drift_loss"][0] for d in a["drifts"]])
        cost = a["final_regret"][0] - st_regret
        acc = a["acc_last100k"][0]
        gap = (acc - base_acc) / (st_acc - base_acc)
        fa = a.get("detector", {}).get("false_alarms_total", "–")
        pct = lambda x, b: "" if lab == "NB2" else f" ({100 * (x - b) / b:+.0f}%)"
        md.append(f"| {lab} | {loss:,.0f}{pct(loss, base_loss)} | {cost:,.0f}{pct(cost, base_cost)} | "
                  f"{'–' if lab == 'NB2' else f'{100 * gap:.0f}%'} | {a['recovery_censored_median']:,.0f} | "
                  f"{100 * acc:.1f}% | {fa} |")
    out = SUMMARY / f"{args.drift_exp}_scorecard.md"
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Step 3 final report on the TEST seeds (0-9 test, 10-19 fresh). Analysis fixed before the results existed.

For every stream and base model (NB1, NB2, NB3): model+addon vs the plain model, per seed and paired.
Primary result (fixed in advance): NB2+addon vs NB2 on the abrupt stream, cost of drift, paired t-test, 20 seeds.

Per-seed metrics:
  regret          cumulative regret vs the 93% reference after 2.5M steps
  cost of drift   regret on the drifting stream minus the same model's regret on the no-drift stream, same seed
  post-drift loss reward lost in the first 100k steps after each drift (mean over drifts)
  recovery        median over drifts of the censored recovery time (no recovery = steps to the next drift)
  final accuracy  last 100k steps
  gap closed      (addon - plain) / (plain without drift - plain) on final accuracy (computed on group means)
  alarms          detector alarms; false = not within 100k (+ transition) steps after a drift

Usage:  python scripts/final_report.py
Writes: results/summary/final_report.{md,json}
"""

import json

import numpy as np
from scipy import stats

from nbandit.data import PROJECT_ROOT
from nbandit.detectors import score_alarms
from nbandit.metrics import drift_summary
from nbandit.runner import load_results

T = 2_500_000
STREAMS = ["abrupt", "gradual", "partial", "recurring"]
TRANSITION = {"gradual": 100_000}
MODELS = ["NB1", "NB2", "NB3"]
ABLATIONS = ["NB2+addon-fastonly", "NB2+addon-replay2", "NB2+addon-noreplay", "NB2+addon-oracle"]
GROUPS = {"seeds 0-9": slice(0, 10), "seeds 10-19": slice(10, 20), "all 20": slice(0, 20)}
OUT = PROJECT_ROOT / "results" / "summary"

_nodrift = {}


def nodrift_regret(model):
    if model not in _nodrift:
        R, _ = load_results("test_stationary", model)
        _nodrift[model] = ((0.93 - R).sum(1), R[:, -100_000:].mean(1))
    return _nodrift[model]


def per_seed(stream, label, base):
    R, runs = load_results(f"test_{stream}", label)
    drifts = runs[0]["drift_points"].tolist()
    gaps = np.diff(drifts + [T])
    regret = (0.93 - R).sum(1)
    st_regret, st_acc = nodrift_regret(base)
    loss, rec = [], []
    for r in R:
        ds = drift_summary(r, drifts)
        loss.append(np.mean([d["post_drift_loss"] for d in ds]))
        rec.append(np.median([d["recovery_steps"] if not np.isnan(d["recovery_steps"]) else g
                              for d, g in zip(ds, gaps)]))
    m = {"regret": regret, "cost": regret - st_regret, "loss": np.array(loss), "recovery": np.array(rec),
         "acc": R[:, -100_000:].mean(1), "st_acc": st_acc}
    if "+addon" in label and not label.endswith("oracle"):  # detector-driven variants
        sc = [score_alarms(r["alarms"], drifts, T, match_window=100_000 + TRANSITION.get(stream, 0)) for r in runs]
        m["alarms"] = np.array([len(r["alarms"]) for r in runs])
        m["false"] = np.array([s["false_alarms"] for s in sc])
        m["missed"] = np.array([s["missed"] for s in sc])
    return m


def compare(a, b, g):
    """a = variant, b = reference; returns per-metric means, % change and paired p-values on group g."""
    out = {}
    for k in ["regret", "cost", "loss", "recovery", "acc"]:
        x, y = a[k][g], b[k][g]
        p = float(stats.ttest_rel(x, y).pvalue) if not np.array_equal(x, y) else float("nan")
        out[k] = {"variant": float(x.mean()), "ref": float(y.mean()),
                  "pct": float(100 * (x.mean() - y.mean()) / y.mean()), "p": p}
    gap = (a["acc"][g].mean() - b["acc"][g].mean()) / (b["st_acc"][g].mean() - b["acc"][g].mean())
    out["gap_closed"] = float(gap)
    for k in ["alarms", "false", "missed"]:
        if k in a:
            out[k] = int(a[k][g].sum())
    return out


def fmt_p(p):
    return "–" if np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def stationary_check():
    rows = []
    for mdl in MODELS:
        Rp, _ = load_results("test_stationary", mdl)
        Ra, runs = load_results("test_stationary", f"{mdl}+addon")
        rows.append({"model": mdl, "alarms": int(sum(len(r["alarms"]) for r in runs)),
                     "acc_plain": float(Rp[:, -100_000:].mean()), "acc_addon": float(Ra[:, -100_000:].mean()),
                     "identical": bool(np.array_equal(Rp, Ra))})
    return rows


def main():
    res = {"stationary": stationary_check(), "streams": {}}
    md = ["# Step 3 final evaluation (TEST seeds 0-19)", "",
          "Settings locked on 2026-11-19 before these runs; nothing was changed after seeing them. "
          "Paired t-tests over seeds. Cost of drift = regret minus the same model's regret without drift (same seed).", ""]
    for stream in STREAMS:
        res["streams"][stream] = {}
        for mdl in MODELS:
            plain, addon = per_seed(stream, mdl, mdl), per_seed(stream, f"{mdl}+addon", mdl)
            res["streams"][stream][mdl] = {gname: compare(addon, plain, g) for gname, g in GROUPS.items()}
        if stream in ("abrupt", "gradual"):
            plain = per_seed(stream, "NB2", "NB2")
            champ = per_seed(stream, "NB2+addon", "NB2")
            res["streams"][stream]["ablations"] = {
                lab: {"vs_NB2": compare(per_seed(stream, lab, "NB2"), plain, GROUPS["all 20"]),
                      "vs_champion": compare(per_seed(stream, lab, "NB2"), champ, GROUPS["all 20"])}
                for lab in ABLATIONS}

    p = res["streams"]["abrupt"]["NB2"]["all 20"]["cost"]
    md += ["## Primary result: NB2+addon vs NB2, abrupt stream (the paper's setting), all 20 seeds", "",
           f"Cost of drift {p['variant']:,.0f} vs {p['ref']:,.0f} ({p['pct']:+.0f}%), paired p = {fmt_p(p['p'])}.", ""]
    md += ["## No-drift check (false-alarm cost)", "", "| Model | alarms (20 runs) | final acc plain | final acc +addon | identical rewards |",
           "|---|---|---|---|---|"]
    for r in res["stationary"]:
        md.append(f"| {r['model']} | {r['alarms']} | {100 * r['acc_plain']:.1f}% | {100 * r['acc_addon']:.1f}% | {r['identical']} |")
    for stream in STREAMS:
        md += ["", f"## {stream.capitalize()} stream: model+addon vs plain model", "",
               "| Model | Seeds | Post-drift loss | Cost of drift | Gap closed | Recovery (median) | Final acc | Alarms / false / missed |",
               "|---|---|---|---|---|---|---|---|"]
        for mdl in MODELS:
            for gname in GROUPS:
                c = res["streams"][stream][mdl][gname]
                cell = lambda k, f="{:,.0f}": (f"{f.format(c[k]['variant'])} vs {f.format(c[k]['ref'])} "
                                               f"({c[k]['pct']:+.0f}%, p {fmt_p(c[k]['p'])})")
                md.append(f"| {mdl} | {gname} | {cell('loss')} | {cell('cost')} | {100 * c['gap_closed']:.0f}% | "
                          f"{cell('recovery')} | {100 * c['acc']['variant']:.1f}% vs {100 * c['acc']['ref']:.1f}% "
                          f"(p {fmt_p(c['acc']['p'])}) | {c.get('alarms', '–')} / {c.get('false', '–')} / {c.get('missed', '–')} |")
        if "ablations" in res["streams"][stream]:
            md += ["", f"### Ablations ({stream}, all 20 seeds; NB2+addon = champion)", "",
                   "| Variant | Cost of drift | vs NB2 | vs champion | Post-drift loss | Final acc | Alarms / false / missed |",
                   "|---|---|---|---|---|---|---|"]
            ch = res["streams"][stream]["NB2"]["all 20"]
            md.append(f"| NB2+addon (champion) | {ch['cost']['variant']:,.0f} | {ch['cost']['pct']:+.0f}% | – | "
                      f"{ch['loss']['variant']:,.0f} | {100 * ch['acc']['variant']:.1f}% | {ch.get('alarms')} / {ch.get('false')} / {ch.get('missed')} |")
            for lab, c in res["streams"][stream]["ablations"].items():
                a, b = c["vs_NB2"], c["vs_champion"]
                md.append(f"| {lab} | {a['cost']['variant']:,.0f} | {a['cost']['pct']:+.0f}% (p {fmt_p(a['cost']['p'])}) | "
                          f"{b['cost']['pct']:+.0f}% (p {fmt_p(b['cost']['p'])}) | {a['loss']['variant']:,.0f} | "
                          f"{100 * a['acc']['variant']:.1f}% | {a.get('alarms', '–')} / {a.get('false', '–')} / {a.get('missed', '–')} |")
    (OUT / "final_report.md").write_text("\n".join(md) + "\n")
    (OUT / "final_report.json").write_text(json.dumps(res, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()

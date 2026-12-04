"""The ablations and the clipped single-model reference of DEVIATIONS section I (entries 40-43). Descriptive
only: no pass/fail.

    python scripts/ablations.py

Writes paper/tables/ablation_2x2_<dev|main|main10>_{cells,contrasts,excess}, the last the post hoc excess drift
regret of entry 46, plus ablation_2x2_<main|main10>_contrasts_<drift>k for each later drift, ablation_c1_grid_dev,
ablation_raw_c1_dev_{methods,contrasts}, reference_nb1_clip_dev{,_configs}, and reference_nb1_main{,_configs}. Dev-seed values combine
results/dev/ and results/ablation/; main10 combines results/main/ and results/more_seeds/ (seeds 0-9, entry 45).
A section whose runs are not all finished is skipped.
"""
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from compare_c1 import (REGRET_SPAN, at_drift, compare, counts_text, diff_cell, drift_comparison,  # noqa: E402
                        excess_table, p_text, recovery_summary, run_metrics, thousands)
from make_tables import SYMBOL, bold, mean_std, pct, pct_header, stack, text, write  # noqa: E402

from nb import algos, metrics  # noqa: E402
from nb.run import COMBINED, collect_all, combined_config, read_config  # noqa: E402

CELLS = [  # (cell, committee weighting, forgetting)
    ("NB3-clip", "EXP3, bandit feedback", "none"),
    ("NB3-clip+EXP3-FS", "EXP3, bandit feedback", "fixed share"),
    ("NB3-clip+C1-alpha0", "selected-arm full information", "none"),
    ("NB3-clip+C1", "selected-arm full information", "fixed share"),
]
CONTRASTS = [  # (what A - B isolates, A, B); entry 41
    ("Forgetting under EXP3", "NB3-clip+EXP3-FS", "NB3-clip"),
    ("Forgetting under C1 weighting", "NB3-clip+C1", "NB3-clip+C1-alpha0"),
    ("Weighting without forgetting", "NB3-clip+C1-alpha0", "NB3-clip"),
    ("Weighting with fixed share", "NB3-clip+C1", "NB3-clip+EXP3-FS"),
]
RAW_METHODS = ["NB3-raw", "NB3-raw+C1", "NB3-clip", "NB3-clip+C1"]
RAW_CONTRASTS = [  # entry 42
    ("C1 without clipping", "NB3-raw+C1", "NB3-raw"),
    ("Clipping under C1", "NB3-clip+C1", "NB3-raw+C1"),
]
CONTRAST_HEADER = ["Contrast", stack("Accuracy,", "stationary (pp)"), ("$p$", "p"), stack("Oracle regret,", "500k--750k"),
                   ("$p$", "p"), stack("Recovery:", "A better /", "tie / B better"), stack("Total oracle", "regret, drift"),
                   ("$p$", "p")]
REFERENCE_METRICS = [  # (label, setting, metric, +1 if higher is better); entry 43
    (pct_header("Accuracy, stationary, last 100k"), "stationary", "accuracy", 1),
    (pct_header("Accuracy, drift, last 100k"), "drift", "accuracy", 1),
    ("Oracle regret, 500k--750k", "drift", "regret", -1),
    ("Total oracle regret, drift", "drift", "total_regret", -1),
]


def load(exps, profile, names):
    """{name: {"stationary"|"drift": [metrics per seed]}} on the seeds and settings of `profile` (a profile or a
    combination in COMBINED), read from results/<exp>/ for each of `exps`; None if a run is missing."""
    cfg, base = combined_config(profile), read_config("base")
    runs = collect_all(exps)
    out = {}
    for name in names:
        missing = {setting: [s for s in cfg["seeds"] if s not in runs.get((name, setting), {})]
                   for setting in cfg["settings"]}
        missing = {setting: seeds for setting, seeds in missing.items() if seeds}
        if missing:
            print(f"  {name} has no run for {missing}")
            return None
        out[name] = {setting: [run_metrics(runs[name, setting][s], drift_every, base["learning_speed_threshold"],
                                           runs[name, "stationary"][s] if drift_every else None)
                               for s in cfg["seeds"]] for setting, drift_every in cfg["settings"].items()}
    return out


def favoring(d, sign):
    """Seeds whose paired difference has the sign that favors A: +1 for accuracy, -1 for regret."""
    return int((sign * d["diffs"] > 0).sum())


def summary_cells(runs):
    st, dr = runs["stationary"], runs["drift"]
    rec = recovery_summary([r["recovery"] for r in dr])
    return [mean_std([r["accuracy"] for r in st], pct), mean_std([r["regret"] for r in dr], thousands),
            counts_text(rec), rec["median"], mean_std([r["total_regret"] for r in dr], thousands)]


def contrast_label(what, a, b):
    return stack(f"{what}:", (f"{a} $-$", f"{a} −"), b, align="l", pos="t")


def contrast_row(what, a, b, m):
    d = compare(m[a], m[b])
    t = metrics.paired([r["total_regret"] for r in m[a]["drift"]], [r["total_regret"] for r in m[b]["drift"]])
    return [contrast_label(what, a, b),
            diff_cell(d["accuracy"], 100, ".2f", favoring(d["accuracy"], 1)), p_text(d["accuracy"]["p"]),
            diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"]),
            f"{d['favor'].count(1)} / {d['favor'].count(0)} / {d['favor'].count(-1)}",
            diff_cell(t, 1, ",.0f", favoring(t, -1)), p_text(t["p"])]


def later_contrast_row(what, a, b, m, i):
    d = drift_comparison(m[a]["drift"], m[b]["drift"], i)
    return [contrast_label(what, a, b),
            diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"]),
            f"{d['favor'].count(1)} / {d['favor'].count(0)} / {d['favor'].count(-1)}"]


def show(title, header, rows):
    print(f"\n{title}")
    print("  " + " | ".join(text(h, "md") for h in header))
    for row in rows:
        print("  " + " | ".join(text(c, "md") for c in row))


def per_seed(m, pairs):
    """Per-seed paired regret differences and recovery outcomes, for the console."""
    for what, a, b in pairs:
        d = compare(m[a], m[b])
        print(f"  {what}: oracle regret 500k-750k, A - B per seed {d['regret']['diffs'].astype(int).tolist()}; "
              f"recovery per seed (1 favors A) {d['favor']}")


def two_by_two(profile, exps):
    print(f"\n2x2 ablation on {profile} (DEVIATIONS entry 41; descriptive)")
    m = load(exps, profile, [cell for cell, _, _ in CELLS])
    if m is None:
        print("  skipped: runs missing")
        return
    cells = [[cell, weighting, forgetting] + summary_cells(m[cell]) for cell, weighting, forgetting in CELLS]
    header = ["Cell", "Committee weighting", "Forgetting", pct_header("Accuracy, stationary, last 100k"),
              "Oracle regret, 500k--750k", "Recovered / not recovered / not learned", "Median recovery",
              "Total oracle regret, drift"]
    write(f"ablation_2x2_{profile}_cells", header, cells)
    show("Cells (mean ± std over seeds; drift-setting values at the first drift)", header, cells)
    contrasts = [contrast_row(what, a, b, m) for what, a, b in CONTRASTS]
    write(f"ablation_2x2_{profile}_contrasts", CONTRAST_HEADER, contrasts)
    show("Contrasts, A - B (seeds favoring A in parentheses)", CONTRAST_HEADER, contrasts)
    per_seed(m, CONTRASTS)
    for i, r in enumerate(m["NB3-clip"]["drift"][0]["later"], 1):
        start = r["drift"]
        header = ["Contrast", f"Oracle regret, {start // 1000}k--{(start + REGRET_SPAN) // 1000}k", ("$p$", "p"),
                  f"Recovery at {start // 1000}k: A better / tie / B better"]
        rows = [later_contrast_row(what, a, b, m, i) for what, a, b in CONTRASTS]
        write(f"ablation_2x2_{profile}_contrasts_{start // 1000}k", header, rows)
        show(f"Contrasts at the drift at {start // 1000}k (secondary)", header, rows)
    header, rows = excess_table(m, "Cell or contrast", [cell for cell, _, _ in CELLS],
                                [(contrast_label(what, a, b), a, b) for what, a, b in CONTRASTS])
    write(f"ablation_2x2_{profile}_excess", header, rows)
    show("Excess drift regret (DEVIATIONS entry 46; post hoc): cells, mean ± std over seeds; contrasts, A - B "
         "(seeds favoring A in parentheses)", header, rows)


def c1_grid():
    print("\nC1 eta x alpha sensitivity on dev (DEVIATIONS entry 42; descriptive)")
    base = read_config("base")
    grid = base["tuning"]["drift"]["grids"]["NB3-clip+C1"]
    chosen = (base["c1"]["eta"], base["c1"]["alpha"])
    configs = list(itertools.product(grid["eta"], grid["alpha"]))
    names = {c: "NB3-clip+C1" if c == chosen else algos.c1_grid_name(*c) for c in configs}
    m = load(["dev", "ablation"], "dev", ["NB3-clip"] + list(names.values()))
    if m is None:
        print("  skipped: runs missing")
        return
    rows = []
    for c in configs:
        name = names[c]
        d = compare(m[name], m["NB3-clip"])
        cells = [f"{c[0]:g}", f"{c[1]:g}"] + summary_cells(m[name])[:4] + [
            diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"])]
        rows.append([bold(cell) for cell in cells] if c == chosen else cells)
    header = [SYMBOL["eta"], SYMBOL["alpha"], pct_header("Accuracy, stationary, last 100k"),
              "Oracle regret, 500k--750k", "Recovered / not recovered / not learned", "Median recovery",
              ("Oracle regret $-$ NB3-clip", "Oracle regret − NB3-clip"), ("$p$", "p")]
    write("ablation_c1_grid_dev", header, rows)
    show("Configurations (the selected one, NB3-clip+C1, in bold)", header, rows)


def raw_c1():
    print("\nNB3-raw+C1 on dev (DEVIATIONS entry 42; descriptive)")
    m = load(["dev", "ablation"], "dev", RAW_METHODS)
    if m is None:
        print("  skipped: runs missing")
        return
    n = len(m["NB3-raw"]["stationary"])
    rows = []
    for name in RAW_METHODS:
        st, dr = m[name]["stationary"], m[name]["drift"]
        rec = recovery_summary([r["recovery"] for r in dr])
        rows.append([name, mean_std([r["accuracy"] for r in st], pct), mean_std([r["accuracy"] for r in dr], pct),
                     mean_std([r["regret"] for r in dr], thousands), counts_text(rec),
                     f"{sum(r['collapsed'] for r in st)} / {sum(r['collapsed'] for r in dr)}",
                     f"{pct(np.mean([r['saturation'] for r in st]))} / {pct(np.mean([r['saturation'] for r in dr]))}"])
    header = ["Method", pct_header("Accuracy, stationary, last 100k"), pct_header("Accuracy, drift, last 100k"),
              "Oracle regret, 500k--750k", "Recovered / not recovered / not learned",
              f"Collapsed runs of {n}, stationary / drift",
              (r"Saturation, $\lambda = 1$, stationary / drift (\%)", "Saturation, λ = 1, stationary / drift (%)")]
    write("ablation_raw_c1_dev_methods", header, rows)
    show("Methods (mean ± std over seeds)", header, rows)
    contrasts = [contrast_row(what, a, b, m) for what, a, b in RAW_CONTRASTS]
    write("ablation_raw_c1_dev_contrasts", CONTRAST_HEADER, contrasts)
    show("Contrasts, A - B (seeds favoring A in parentheses)", CONTRAST_HEADER, contrasts)
    per_seed(m, RAW_CONTRASTS)
    for name in ("NB3-raw", "NB3-raw+C1"):
        print(f"  {name} per seed: stationary accuracy "
              f"{[round(r['accuracy'], 4) for r in m[name]['stationary']]}; recovery "
              f"{[r['recovery'][0] for r in at_drift(m[name]['drift'], 0)]}")


def single_model_reference(keyword, exps, profile, table, title):
    """The 15 configurations of `keyword` (NB1 or NB1-clip) against NB3-clip+C1: best, median, and worst in
    hindsight per metric (DEVIATIONS entries 18 and 43)."""
    print(f"\n{title}")
    names = algos.expand([keyword], read_config("base"))
    m = load(exps, profile, names + ["NB3-clip+C1"])
    if m is None:
        print("  skipped: runs missing")
        return
    n = len(m["NB3-clip+C1"]["stationary"])
    rows = []
    for name in names:
        st, dr = m[name]["stationary"], m[name]["drift"]
        rec = recovery_summary([r["recovery"] for r in dr])
        rows.append([name, mean_std([r["accuracy"] for r in st], pct), mean_std([r["accuracy"] for r in dr], pct),
                     mean_std([r["regret"] for r in dr], thousands), counts_text(rec), rec["median"],
                     f"{sum(r['collapsed'] for r in st)} / {sum(r['collapsed'] for r in dr)}"])
    header = ["Configuration", pct_header("Accuracy, stationary, last 100k"), pct_header("Accuracy, drift, last 100k"),
              "Oracle regret, 500k--750k", "Recovered / not recovered / not learned", "Median recovery",
              f"Collapsed runs of {n}, stationary / drift"]
    write(f"{table}_configs", header, rows)
    show("Configurations (mean ± std over seeds)", header, rows)
    rows = []
    for label, setting, key, sign in REFERENCE_METRICS:
        means = {name: np.mean([r[key] for r in m[name][setting]]) for name in names}
        ranked = sorted(names, key=lambda name: -sign * means[name])
        fmt, scale, spec = (pct, 100, ".2f") if key == "accuracy" else (thousands, 1, ",.0f")
        c1 = [r[key] for r in m["NB3-clip+C1"][setting]]
        d = metrics.paired(c1, [r[key] for r in m[ranked[0]][setting]])
        rows.append([label] + [f"{fmt(means[name])} ({name})" for name in (ranked[0], ranked[len(ranked) // 2],
                                                                            ranked[-1])]
                    + [mean_std(c1, fmt), diff_cell(d, scale, spec, favoring(d, sign)), p_text(d["p"])])
    header = ["Metric", "Best in hindsight", "Median", "Worst", "NB3-clip+C1",
              ("NB3-clip+C1 $-$ best", "NB3-clip+C1 − best"), ("$p$", "p")]
    write(table, header, rows)
    show("Best, median, and worst of the 15 configurations in hindsight, per metric; differences in pp for "
         "accuracy (seeds favoring NB3-clip+C1 in parentheses)", header, rows)


if __name__ == "__main__":
    two_by_two("dev", ["dev", "ablation"])
    two_by_two("main", ["main"])
    two_by_two("main10", COMBINED["main10"])
    c1_grid()
    raw_c1()
    single_model_reference("NB1-clip", ["dev", "ablation"], "dev", "reference_nb1_clip_dev",
                           "Clipped single-model reference NB1-clip on dev (DEVIATIONS entry 43; descriptive)")
    single_model_reference("NB1", ["main"], "main", "reference_nb1_main",
                           "Single-model reference NB1 on main (DEVIATIONS entry 18; in hindsight)")

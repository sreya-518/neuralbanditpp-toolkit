"""The alternative drift scenarios of DEVIATIONS entry 44. Descriptive only: no pass/fail.

    python scripts/scenarios.py

Each setting of configs/scenarios.yaml is one drift scenario on seeds 0-4. At each drift d of period D, the
oracle regret is taken over the min(250k, D) rounds from d, and recovery is measured from the end of the change
(d, or d + transition for the gradual drift) against the accuracy over the 10k rounds before d, censored at the
next drift point and at 500k rounds. The first drift is primary, the later ones secondary. The excess drift
regret of entry 46 (post hoc) subtracts the oracle regret of the same method and seed's stationary run in
results/main/ over the same window. Writes paper/tables/scenario_<scenario>_{methods,contrasts,drifts} and
scenario_summary.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from ablations import CONTRASTS as CELL_CONTRASTS, favoring, show  # noqa: E402
from compare_c1 import (REGRET_SPAN, counts_text, diff_cell, outcome, p_text, recovery_summary,  # noqa: E402
                        thousands, times)
from make_tables import mean_std, pct, pct_header, stack, write  # noqa: E402

from nb import algos, metrics  # noqa: E402
from nb.run import collect, read_config  # noqa: E402

PROFILE = "scenarios"
RECOVERY_LIMIT = 500_000
CONTRASTS = ([("C1", "NB3-clip+C1", "NB3-clip")] + CELL_CONTRASTS
             + [("Against LinUCB", "NB3-clip+C1", "LinUCB"), ("Against CTS", "NB3-clip+C1", "CTS")])


def run_metrics(arrays, drift_every, spec, learned, stationary):
    """Last-100k accuracy, total oracle regret, the collapse flag, and per drift: pre, regret, excess (against the
    same seed's `stationary` run), recovery."""
    c = arrays["correct"]
    T = len(c) * metrics.BLOCK
    span = min(REGRET_SPAN, drift_every)
    lag = spec["transition"] if spec.get("kind") == "gradual" else 0
    drifts = []
    for d in range(drift_every, T, drift_every):
        start = d + lag
        limit = min(RECOVERY_LIMIT, d + drift_every - start)
        drifts.append({"drift": d, "window": (d, d + span), "pre": metrics.accuracy(c, d - metrics.WINDOW, d),
                       "regret": metrics.window_regret(c, d, d + span),
                       "excess": metrics.excess_regret(c, stationary["correct"], d, d + span),
                       "recovery": metrics.recovery_outcome(c, d, learned, start=start, limit=limit)})
    return {"accuracy": metrics.last_accuracy(c), "total_regret": metrics.window_regret(c, 0, T),
            "collapsed": metrics.collapsed(c, drift_every), "drifts": drifts}


def load():
    """(seeds, {scenario: {method: [metrics per seed]}}), leaving out scenarios with a missing run, including a
    missing stationary run in results/main/."""
    cfg, base = read_config(PROFILE), read_config("base")
    runs, main = collect(PROFILE), collect("main")
    names = algos.expand(cfg["algos"], base)
    out = {}
    for scenario, drift_every in cfg["settings"].items():
        missing = {name: [s for s in cfg["seeds"] if s not in runs.get((name, scenario), {})
                          or s not in main.get((name, "stationary"), {})] for name in names}
        missing = {name: seeds for name, seeds in missing.items() if seeds}
        if missing:
            print(f"scenario {scenario} skipped: no run, or no stationary run in results/main/, for {missing}")
            continue
        spec = cfg.get("drift", {}).get(scenario, {})
        out[scenario] = {name: [run_metrics(runs[name, scenario][s], drift_every, spec,
                                            base["learning_speed_threshold"], main[name, "stationary"][s])
                                for s in cfg["seeds"]]
                         for name in names}
    return cfg["seeds"], out


def check_against_main():
    """Entry 44's check: before its first drift, every scenario run equals main's drift-setting run."""
    cfg = read_config(PROFILE)
    runs, main = collect(PROFILE), collect("main")
    mismatched, checked = [], 0
    for (name, scenario), by_seed in sorted(runs.items()):
        blocks = cfg["settings"][scenario] // metrics.BLOCK
        for seed, arrays in sorted(by_seed.items()):
            checked += 1
            if not np.array_equal(arrays["correct"][:blocks], main[name, "drift"][seed]["correct"][:blocks]):
                mismatched.append(f"{name}, {scenario}, seed {seed}")
    print(f"Check (DEVIATIONS entry 44): before the first drift, {checked - len(mismatched)} of {checked} scenario "
          f"runs equal main's drift-setting runs" + (f"; mismatched: {mismatched}" if mismatched else ""))


def window_text(r):
    return f"{r['window'][0] // 1000}k--{r['window'][1] // 1000}k"


def at(runs, i):
    return [r["drifts"][i] for r in runs]


def contrast(a, b, i):
    """Paired regret and per-seed recovery comparison of runs `a` and `b` at drift i, and the total regret."""
    ra, rb = at(a, i), at(b, i)
    return {"regret": metrics.paired([r["regret"] for r in ra], [r["regret"] for r in rb]),
            "excess": metrics.paired([r["excess"] for r in ra], [r["excess"] for r in rb]),
            "favor": [metrics.compare_recovery(x["recovery"], y["recovery"]) for x, y in zip(ra, rb)],
            "total": metrics.paired([r["total_regret"] for r in a], [r["total_regret"] for r in b]),
            "accuracy": metrics.paired([r["accuracy"] for r in a], [r["accuracy"] for r in b])}


def favor_text(favor):
    return f"{favor.count(1)} / {favor.count(0)} / {favor.count(-1)}"


def report(scenario, m, seeds):
    names, n = list(m), len(seeds)
    first = m["NB3-clip"][0]["drifts"]
    print(f"\nScenario {scenario}, seeds {seeds}: drifts at {[r['drift'] // 1000 for r in first]}k "
          "(DEVIATIONS entry 44; descriptive)")
    window = window_text(first[0])

    header = ["Method", pct_header("Accuracy, last 100k"), f"Oracle regret, {window}",
              f"Excess drift regret, {window}", "Recovered / not recovered / not learned", "Median recovery",
              "Total oracle regret", f"Collapsed runs of {n}"]
    rows = []
    for name in names:
        rec = recovery_summary([r["recovery"] for r in at(m[name], 0)])
        rows.append([name, mean_std([r["accuracy"] for r in m[name]], pct),
                     mean_std([r["regret"] for r in at(m[name], 0)], thousands),
                     mean_std([r["excess"] for r in at(m[name], 0)], thousands), counts_text(rec), rec["median"],
                     mean_std([r["total_regret"] for r in m[name]], thousands),
                     str(sum(r["collapsed"] for r in m[name]))])
    write(f"scenario_{scenario}_methods", header, rows)
    show("Methods (mean ± std over seeds; regret, excess drift regret, and recovery at the first drift)", header, rows)

    header = ["Contrast", f"Oracle regret, {window}", ("$p$", "p"), f"Excess drift regret, {window}", ("$p$", "p"),
              "Recovery at the first drift: A better / tie / B better", "Total oracle regret", ("$p$", "p"),
              "Accuracy, last 100k (pp)", ("$p$", "p")]
    rows = []
    for what, a, b in CONTRASTS:
        d = contrast(m[a], m[b], 0)
        rows.append([(f"{what}: {a} $-$ {b}", f"{what}: {a} − {b}"),
                     diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"]),
                     diff_cell(d["excess"], 1, ",.0f", favoring(d["excess"], -1)), p_text(d["excess"]["p"]),
                     favor_text(d["favor"]), diff_cell(d["total"], 1, ",.0f", favoring(d["total"], -1)),
                     p_text(d["total"]["p"]), diff_cell(d["accuracy"], 100, ".2f", favoring(d["accuracy"], 1)),
                     p_text(d["accuracy"]["p"])])
    write(f"scenario_{scenario}_contrasts", header, rows)
    show("Contrasts, A - B (seeds favoring A in parentheses; regret and recovery at the first drift)", header, rows)

    header = (["Drift", "Regret window"] + names
              + [("NB3-clip+C1 $-$ NB3-clip", "NB3-clip+C1 − NB3-clip"), ("$p$", "p"),
                 "Recovery, NB3-clip+C1 better / tie / worse", "Recovered, NB3-clip+C1 / NB3-clip",
                 "Recovery time, mean paired difference if every run recovered"])
    rows = []
    for i, r in enumerate(first):
        d = contrast(m["NB3-clip+C1"], m["NB3-clip"], i)
        ta, tb = (times([x["recovery"] for x in at(m[name], i)]) for name in ("NB3-clip+C1", "NB3-clip"))
        both = np.isfinite(ta).all() and np.isfinite(tb).all()
        t = metrics.paired(ta, tb) if both else None
        rows.append([f"{r['drift'] // 1000}k" + ("" if i == 0 else " (secondary)"), window_text(r)]
                    + [mean_std([x["regret"] for x in at(m[name], i)], thousands) for name in names]
                    + [diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"]),
                       favor_text(d["favor"]), f"{int(np.isfinite(ta).sum())} / {int(np.isfinite(tb).sum())}",
                       f"{t['mean']:+,.0f} rounds (p = {p_text(t['p'])})" if t else "n/a"])
    write(f"scenario_{scenario}_drifts", header, rows)
    show("Oracle regret after each drift (mean ± std over seeds)", header, rows)

    print("  Per seed, recovery at each drift")
    for name in names:
        print(f"    {name}: " + "; ".join(f"s{seed} " + ", ".join(outcome(r["recovery"]) for r in run["drifts"])
                                         for seed, run in zip(seeds, m[name])))
    d = contrast(m["NB3-clip+C1"], m["NB3-clip"], 0)
    print(f"  NB3-clip+C1 - NB3-clip, oracle regret at the first drift per seed: "
          f"{d['regret']['diffs'].astype(int).tolist()}; excess drift regret per seed: "
          f"{d['excess']['diffs'].astype(int).tolist()}")
    for name in names:
        pre = np.array([[r["pre"] for r in run["drifts"]] for run in m[name]])
        print(f"  {name}: accuracy over the 10k rounds before each drift, seed mean "
              f"{np.round(pre.mean(axis=0), 4).tolist()}")


def summary_row(scenario, m):
    """NB3-clip+C1 against NB3-clip at the first drift of one scenario, for scenario_summary."""
    a, b = m["NB3-clip+C1"], m["NB3-clip"]
    d = contrast(a, b, 0)
    first = b[0]["drifts"][0]
    return [scenario, f"{first['drift'] // 1000}k", window_text(first),
            mean_std([r["regret"] for r in at(b, 0)], thousands), mean_std([r["regret"] for r in at(a, 0)], thousands),
            diff_cell(d["regret"], 1, ",.0f", favoring(d["regret"], -1)), p_text(d["regret"]["p"]),
            favor_text(d["favor"]), f"{pct(np.mean([r['accuracy'] for r in b]))} / {pct(np.mean([r['accuracy'] for r in a]))}"]


if __name__ == "__main__":
    check_against_main()
    seeds, by_scenario = load()
    for scenario, m in by_scenario.items():
        report(scenario, m, seeds)
    if len(by_scenario) == len(read_config(PROFILE)["settings"]):
        write("scenario_summary", ["Scenario", stack("Drift", "every"), stack("Oracle regret", "window"),
                                   "NB3-clip", "NB3-clip+C1", stack("NB3-clip+C1", ("$-$ NB3-clip", "− NB3-clip")),
                                   ("$p$", "p"), stack("Recovery,", "NB3-clip+C1 better", "/ tie / worse"),
                                   stack("Accuracy, last", "100k, NB3-clip /", pct_header("NB3-clip+C1"))],
              [summary_row(scenario, m) for scenario, m in by_scenario.items()])

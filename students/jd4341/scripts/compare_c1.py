"""`NB3-clip+C1` against `NB3-clip`, with the ablations, on one profile's runs (DEVIATIONS entries 20 and 37-39).

    python scripts/compare_c1.py dev|main|main10

Prints per-seed values, paired differences, and the criteria of entry 20 at the first drift, then the
secondary results of entry 39: each later drift and the total oracle regret, and the post hoc excess drift
regret of entry 46. Writes paper/tables/c1_<profile>_{methods,paired,recovery,secondary,excess,criteria}, plus
c1_<profile>_recovery_<drift>k for each later drift. main10 is main with seeds 5-9 (entry 45): no criteria, and
c1_main10_agreement compares it with seeds 0-4.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from make_tables import REGRET_SPAN, mean_std, pct, pct_header, text, thousands, write  # noqa: E402

from nb import metrics  # noqa: E402
from nb.run import COMBINED, read_config, view  # noqa: E402

METHODS = ["NB3-raw", "NB3-clip", "NB3-clip+C1", "NB3-clip+C1-alpha0"]
PAIRS = [  # (A, B, what A - B isolates)
    ("NB3-clip+C1", "NB3-clip", "C1"),
    ("NB3-clip", "NB3-raw", "clipping alone"),
    ("NB3-clip+C1-alpha0", "NB3-clip", "Hedge weighting without forgetting"),
    ("NB3-clip+C1", "NB3-clip+C1-alpha0", "forgetting"),
]
N_SEEDS, MIN_FAVOR = 5, 3  # entry 20: at least 3 of the 5 seeds
WORD = {True: "pass", False: "fail"}


def run_metrics(arrays, drift_every, learned, stationary=None):
    """Metrics of one run. A drift run has "pre", "regret", and "recovery" for its first drift, and the same
    three for each later drift in "later"; given the same seed's `stationary` run, each drift also has "excess",
    the excess drift regret of entry 46."""
    c = arrays["correct"]
    T = len(c) * metrics.BLOCK
    saturation = float(np.mean(arrays["saturation_lr1"])) if "saturation_lr1" in arrays else np.nan  # no lambda = 1 net
    out = {"accuracy": metrics.last_accuracy(c), "collapsed": metrics.collapsed(c, drift_every),
           "saturation": saturation, "total_regret": metrics.window_regret(c, 0, T)}
    if drift_every:
        at = [{"drift": d, "pre": metrics.accuracy(c, d - metrics.WINDOW, d),
               "regret": metrics.window_regret(c, d, d + REGRET_SPAN),
               "recovery": metrics.recovery_outcome(c, d, learned)} for d in range(drift_every, T, drift_every)]
        if stationary is not None:
            for r in at:
                r["excess"] = metrics.excess_regret(c, stationary["correct"], r["drift"], r["drift"] + REGRET_SPAN)
            before = drift_every // metrics.BLOCK
            out["matches_stationary"] = bool(np.array_equal(c[:before], stationary["correct"][:before]))
        out.update(at[0])
        out["later"] = at[1:]
    return out


def load(profile):
    """(seeds, {method: {"stationary"|"drift": [metrics per seed]}}) for the methods the profile runs. A method
    with a missing run is left out; None if that method is NB3-clip or NB3-clip+C1."""
    (cfg, runs), base = view(profile), read_config("base")
    out = {}
    for name in [name for name in METHODS if name in cfg["algos"]]:
        missing = {setting: [s for s in cfg["seeds"] if s not in runs.get((name, setting), {})]
                   for setting in cfg["settings"]}
        missing = {setting: seeds for setting, seeds in missing.items() if seeds}
        if missing:
            print(f"left out of the C1 comparison on {profile}: {name}, which has no run for {missing}")
            if name in ("NB3-clip", "NB3-clip+C1"):
                return None
            continue
        out[name] = {setting: [run_metrics(runs[name, setting][s], drift_every, base["learning_speed_threshold"],
                                           runs[name, "stationary"][s] if drift_every else None)
                               for s in cfg["seeds"]] for setting, drift_every in cfg["settings"].items()}
    return cfg["seeds"], out


def at_drift(runs, i):
    """Each seed's metrics at drift i of the drift setting (0 is the first drift)."""
    return [r if i == 0 else r["later"][i - 1] for r in runs]


def outcome(o):
    return f"{o[1] / 1000:.0f}k" if o[0] == "recovered" else o[0]


def times(outcomes):
    """Recovery times, with inf for runs that have none (not recovered or not learned)."""
    return np.array([o[1] if o[0] == "recovered" else np.inf for o in outcomes], dtype=float)


def recovery_summary(outcomes):
    t = times(outcomes)
    counts = {k: sum(o[0] == k for o in outcomes) for k in ("recovered", "not recovered", "not learned")}
    median = np.median(t)
    rec = t[np.isfinite(t)]
    return {"counts": counts, "median": f"{median / 1000:.0f}k" if np.isfinite(median) else "undefined",
            "mean_recovered": f"{rec.mean() / 1000:.0f}k (n = {rec.size})" if rec.size else "none (n = 0)"}


def counts_text(summary):
    c = summary["counts"]
    return f"{c['recovered']} / {c['not recovered']} / {c['not learned']}"


def diff_cell(d, scale, fmt, favor):
    """mean ± std of paired differences, with the number of seeds favoring A in parentheses."""
    m, s = scale * d["mean"], scale * d["std"]
    n = len(d["diffs"])
    tex = f"{m:+{fmt}} \\pm {s:{fmt}}".replace(",", "{,}")  # a bare comma in math mode is followed by a space
    return (f"${tex}$ ({favor}/{n})", f"{m:+{fmt}} ± {s:{fmt}} ({favor}/{n})")


def p_text(p):
    return "n/a" if np.isnan(p) else f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def excess_table(m, first, names, pairs):
    """(header, rows) of the post hoc excess drift regret (entry 46) at each drift: mean ± std over seeds for each
    method in `names`, then the paired difference A − B, with the seeds favoring A, for each (label, A, B) in `pairs`."""
    drifts = [m[names[0]]["drift"][0]] + m[names[0]]["drift"][0]["later"]

    def values(name, i):
        return [r["excess"] for r in at_drift(m[name]["drift"], i)]

    header = [first]
    for r in drifts:
        header += [f"Excess drift regret, {r['drift'] // 1000}k--{(r['drift'] + REGRET_SPAN) // 1000}k", ("$p$", "p")]
    rows = [[name] + [cell for i in range(len(drifts)) for cell in (mean_std(values(name, i), thousands), "")]
            for name in names]
    for label, a, b in pairs:
        row = [label]
        for i in range(len(drifts)):
            d = metrics.paired(values(a, i), values(b, i))
            row += [diff_cell(d, 1, ",.0f", int((d["diffs"] < 0).sum())), p_text(d["p"])]
        rows.append(row)
    return header, rows


def drift_comparison(a, b, i):
    """Paired regret and the per-seed recovery comparison of drift-setting runs `a` and `b` at drift i."""
    ra, rb = at_drift(a, i), at_drift(b, i)
    oa, ob = [r["recovery"] for r in ra], [r["recovery"] for r in rb]
    ta, tb = times(oa), times(ob)
    censored = int(np.sum(~np.isfinite(ta)) + np.sum(~np.isfinite(tb)))
    return {"regret": metrics.paired([r["regret"] for r in ra], [r["regret"] for r in rb]),
            "favor": [metrics.compare_recovery(x, y) for x, y in zip(oa, ob)],
            "recovered": (int(np.isfinite(ta).sum()), int(np.isfinite(tb).sum())), "censored": censored,
            "recovery": None if censored else metrics.paired(ta, tb)}


def compare(a, b):
    """Paired comparisons of method `a` minus method `b`; drift-setting metrics at the first drift."""
    accuracy = {k: metrics.paired([r["accuracy"] for r in a[s]], [r["accuracy"] for r in b[s]])
                for k, s in (("accuracy", "stationary"), ("accuracy_drift", "drift"))}
    return {**accuracy, **drift_comparison(a["drift"], b["drift"], 0)}


def criteria(m, i):
    """Entry 20's criteria for NB3-clip+C1 against NB3-clip at drift i, with the stationary guard."""
    c1, clip = ({"regret": [r["regret"] for r in at_drift(m[k]["drift"], i)],
                 "recovery": [r["recovery"] for r in at_drift(m[k]["drift"], i)],
                 "accuracy": [r["accuracy"] for r in m[k]["stationary"]]} for k in ("NB3-clip+C1", "NB3-clip"))
    return metrics.c1_criteria(c1, clip, MIN_FAVOR)


def recovery_text(d, n):
    wins, ties, losses = d["favor"].count(1), d["favor"].count(0), d["favor"].count(-1)
    c = d["censored"]
    rec = (f"mean and t-test skipped ({c} run{'s' if c != 1 else ''} without a recovery time)" if d["recovery"] is None
           else f"{diff_cell(d['recovery'], 1, ',.0f', wins)[1]} rounds, p = {p_text(d['recovery']['p'])}")
    return (f"A better on {wins}, tie on {ties}, B better on {losses} of {n} seeds; recovered "
            f"A {d['recovered'][0]}/{n}, B {d['recovered'][1]}/{n}; {rec}")


def report(profile):
    loaded = load(profile)
    if loaded is None:
        return
    seeds, m = loaded
    n, names = len(seeds), list(m)
    pairs = [p for p in PAIRS if p[0] in m and p[1] in m]
    later = [r["drift"] for r in m["NB3-clip"]["drift"][0]["later"]]
    status = ("Preliminary: final claims come only from seeds 0-4." if profile == "dev"
              else "Secondary (DEVIATIONS entry 45): the primary claim stays on seeds 0-4." if profile in COMBINED
              else "Evaluation seeds: the final claims of DEVIATIONS entry 39.")
    print(f"\nC1 comparison on {profile}, seeds {seeds}. {status}")

    print("\nPer seed: stationary last-100k accuracy | for each drift: accuracy over the 10k rounds before it, "
          "oracle regret over the 250k rounds after it, recovery | collapse flags (stationary/drift)")
    for name in names:
        print(f"  {name}")
        for i, seed in enumerate(seeds):
            st, dr = m[name]["stationary"][i], m[name]["drift"][i]
            drifts = "; ".join(f"{r['drift'] // 1000}k: pre {r['pre']:.4f}, regret {r['regret']:,}, "
                               f"{outcome(r['recovery'])}" for r in [dr] + dr["later"])
            print(f"    s{seed}: {st['accuracy']:.4f} | {drifts} | collapsed {st['collapsed']}/{dr['collapsed']}")

    print("\nPer method (mean ± std over seeds; drift-setting regret and recovery at the first drift)")
    method_rows = []
    for name in names:
        st, dr = m[name]["stationary"], m[name]["drift"]
        rec = recovery_summary([r["recovery"] for r in dr])
        c = rec["counts"]
        collapsed = (sum(r["collapsed"] for r in st), sum(r["collapsed"] for r in dr))
        sat = (np.mean([r["saturation"] for r in st]), np.mean([r["saturation"] for r in dr]))
        acc_st, acc_dr = [r["accuracy"] for r in st], [r["accuracy"] for r in dr]
        regrets = [r["regret"] for r in dr]
        print(f"  {name}: stationary accuracy {100 * np.mean(acc_st):.2f} ± {100 * np.std(acc_st, ddof=1):.2f}%, "
              f"drift last-100k accuracy {100 * np.mean(acc_dr):.2f} ± {100 * np.std(acc_dr, ddof=1):.2f}%, "
              f"post-drift oracle regret {np.mean(regrets):,.0f} ± {np.std(regrets, ddof=1):,.0f}")
        print(f"    recovery: {c['recovered']} recovered, {c['not recovered']} not recovered, "
              f"{c['not learned']} not learned (of {n}); median {rec['median']}; "
              f"mean over recovered runs {rec['mean_recovered']} (description only)")
        print(f"    collapsed runs (accuracy < 0.5): stationary {collapsed[0]}/{n}, drift {collapsed[1]}/{n}; "
              f"saturation (lambda = 1, mean over the run): stationary {100 * sat[0]:.1f}%, drift {100 * sat[1]:.1f}%")
        method_rows.append([name, mean_std(acc_st, pct), mean_std(acc_dr, pct), mean_std(regrets, thousands),
                            counts_text(rec), rec["median"], rec["mean_recovered"], f"{collapsed[0]} / {collapsed[1]}"])

    print("\nPaired differences, A - B (seeds favoring A in parentheses; drift-setting values at the first drift)")
    paired_rows = []
    for a, b, what in pairs:
        d = compare(m[a], m[b])
        acc_favor = int((d["accuracy"]["diffs"] > 0).sum())
        drift_favor = int((d["accuracy_drift"]["diffs"] > 0).sum())
        regret_favor = int((d["regret"]["diffs"] < 0).sum())
        print(f"  {a} - {b} ({what})")
        print(f"    stationary last-100k accuracy: {diff_cell(d['accuracy'], 100, '.2f', acc_favor)[1]} pp, "
              f"p = {p_text(d['accuracy']['p'])}; per seed {np.round(100 * d['accuracy']['diffs'], 2).tolist()}")
        print(f"    drift last-100k accuracy: {diff_cell(d['accuracy_drift'], 100, '.2f', drift_favor)[1]} pp, "
              f"p = {p_text(d['accuracy_drift']['p'])}; per seed "
              f"{np.round(100 * d['accuracy_drift']['diffs'], 2).tolist()}")
        print(f"    post-drift oracle regret: {diff_cell(d['regret'], 1, ',.0f', regret_favor)[1]}, "
              f"p = {p_text(d['regret']['p'])}; per seed {d['regret']['diffs'].astype(int).tolist()}")
        print(f"    recovery: {recovery_text(d, n)}")
        paired_rows.append([(f"{a} $-$ {b}", f"{a} − {b}"), diff_cell(d["accuracy"], 100, ".2f", acc_favor),
                            p_text(d["accuracy"]["p"]), diff_cell(d["regret"], 1, ",.0f", regret_favor),
                            p_text(d["regret"]["p"]),
                            f"{d['favor'].count(1)} / {d['favor'].count(0)} / {d['favor'].count(-1)}"])

    print("\nSecondary results (DEVIATIONS entry 39), A - B")
    for a, b, what in pairs:
        print(f"  {a} - {b} ({what})")
        for i, start in enumerate(later, 1):
            d = drift_comparison(m[a]["drift"], m[b]["drift"], i)
            print(f"    oracle regret {start // 1000}k-{(start + REGRET_SPAN) // 1000}k: "
                  f"{diff_cell(d['regret'], 1, ',.0f', int((d['regret']['diffs'] < 0).sum()))[1]}, "
                  f"p = {p_text(d['regret']['p'])}; per seed {d['regret']['diffs'].astype(int).tolist()}")
            print(f"    recovery at {start // 1000}k: {recovery_text(d, n)}")
        for setting in ("stationary", "drift"):
            t = metrics.paired([r["total_regret"] for r in m[a][setting]], [r["total_regret"] for r in m[b][setting]])
            print(f"    total oracle regret, {setting}: "
                  f"{diff_cell(t, 1, ',.0f', int((t['diffs'] < 0).sum()))[1]}, p = {p_text(t['p'])}")

    excess = excess_table(m, "Method or difference", ["NB3-clip", "NB3-clip+C1"],
                          [(("NB3-clip+C1 $-$ NB3-clip", "NB3-clip+C1 − NB3-clip"), "NB3-clip+C1", "NB3-clip")])
    print("\nExcess drift regret (DEVIATIONS entry 46; post hoc, descriptive): the drift run's oracle regret over the "
          f"{REGRET_SPAN // 1000}k rounds after each drift minus the same seed's stationary run's over the same rounds")
    for row in [excess[0]] + excess[1]:
        print("  " + " | ".join(text(c, "md") for c in row))
    matches = [r["matches_stationary"] for name in names for r in m[name]["drift"]]
    print(f"  Check: before the first drift, {sum(matches)} of {len(matches)} drift runs equal the same seed's "
          "stationary run")

    criteria_table = None
    if n != N_SEEDS:
        print(f"\nThe criteria of DEVIATIONS entry 20 are defined for {N_SEEDS} seeds; not applied to {n}.")
    else:
        criteria_table = criteria_rows(m, later)
        label = "preliminary" if profile == "dev" else "evaluation seeds"
        print(f"\nCriteria for NB3-clip+C1 against NB3-clip (DEVIATIONS entries 20 and 39; at least {MIN_FAVOR} "
              f"of {n} seeds; {label})")
        for name, result, evidence in criteria_table:
            print(f"  {text(name, 'md')}: {result.upper()} ({evidence})")

    write(f"c1_{profile}_methods",
          ["Method", pct_header("Accuracy, stationary, last 100k"), pct_header("Accuracy, drift, last 100k"),
           "Oracle regret, 500k--750k", "Recovered / not recovered / not learned", "Median recovery",
           "Mean recovery, recovered runs", "Collapsed runs, stationary / drift"], method_rows)
    write(f"c1_{profile}_paired",
          [("A $-$ B", "A − B"), "Accuracy, stationary (pp)", ("$p$", "p"), "Oracle regret, 500k--750k",
           ("$p$", "p"), "Recovery: A better / tie / B better"], paired_rows)
    for i, start in enumerate([m["NB3-clip"]["drift"][0]["drift"]] + later):
        suffix = "" if i == 0 else f"_{start // 1000}k"
        write(f"c1_{profile}_recovery{suffix}", ["Seed"] + names,
              [[str(seed)] + [outcome(at_drift(m[name]["drift"], i)[j]["recovery"]) for name in names]
               for j, seed in enumerate(seeds)])
    write(f"c1_{profile}_secondary", ["Quantity", "NB3-clip", "NB3-clip+C1",
                                      ("Difference, C1 $-$ NB3-clip", "Difference, C1 − NB3-clip"), ("$p$", "p")],
          secondary_rows(m))
    write(f"c1_{profile}_excess", *excess)
    if criteria_table:
        write(f"c1_{profile}_criteria", ["Criterion", "Result", "Evidence"],
              [[name, result, evidence_cell(evidence)] for name, result, evidence in criteria_table],
              spec=r"p{0.34\linewidth}lp{0.54\linewidth}")
    if profile in COMBINED:
        first = load(COMBINED[profile][0])
        if first is not None:
            rows = agreement_rows(m, first[1])
            write(f"c1_{profile}_agreement", [("Mean paired difference, NB3-clip+C1 $-$ NB3-clip",
                                               "Mean paired difference, NB3-clip+C1 − NB3-clip"),
                                              f"Seeds {first[0][0]}--{first[0][-1]}",
                                              f"Seeds {seeds[0]}--{seeds[-1]}", "Sign"], rows)
            print(f"\nAgreement with seeds {first[0]} (DEVIATIONS entry 45)")
            for row in rows:
                print("  " + " | ".join(text(c, "md") for c in row))


def agreement_rows(many, few):
    """Entry 45: the more-seeds result disagrees if the sign of a mean paired difference differs."""
    rows = []
    for label, key, scale, spec in (("Oracle regret, 500k--750k", "regret", 1, "+,.0f"),
                                    ("Accuracy, stationary, last 100k (pp)", "accuracy", 100, "+.2f")):
        a, b = (scale * compare(m["NB3-clip+C1"], m["NB3-clip"])[key]["mean"] for m in (few, many))
        rows.append([label, f"{a:{spec}}", f"{b:{spec}}", "agrees" if np.sign(a) == np.sign(b) else "disagrees"])
    a, b = (compare(m["NB3-clip+C1"], m["NB3-clip"])["recovery"] for m in (few, many))
    sign = "n/a" if a is None or b is None else "same" if np.sign(a["mean"]) == np.sign(b["mean"]) else "differs"
    rows.append(["Recovery time at 500k if every run recovered, rounds (not part of the check)",
                 *("n/a" if r is None else f"{r['mean']:+,.0f}" for r in (a, b)), sign])
    return rows


def evidence_cell(evidence):
    """(LaTeX, Markdown) of an Evidence cell: in LaTeX, signs are set as math and p-values as m × 10^e."""
    tex = re.sub(r"p = (\d(?:\.\d+)?)e([-+]\d+)", lambda m: f"$p = {m[1]} \\times 10^{{{int(m[2])}}}$", evidence)
    tex = re.sub(r"(?<![\w${])([-+])(?=\d)", r"$\1$", tex)
    return re.sub(r"(?<!\$)\bp = ", "$p$ = ", tex), evidence


def regret_evidence(d):
    favor, n = int((d["regret"]["diffs"] < 0).sum()), len(d["favor"])
    return (f"mean paired difference {d['regret']['mean']:+,.0f}; {favor}/{n} seeds favor C1; "
            f"p = {p_text(d['regret']['p'])}")


def recovery_evidence(d):
    n, c = len(d["favor"]), d["censored"]
    counts = (f"{d['favor'].count(1)}/{n} seeds favor C1; recovered: NB3-clip+C1 {d['recovered'][0]}/{n}, "
              f"NB3-clip {d['recovered'][1]}/{n}")
    if d["recovery"] is None:
        return f"{counts}; {c} run{'s' if c != 1 else ''} without a recovery time, so the mean condition does not apply"
    mean = d["recovery"]["mean"]
    favors = "NB3-clip+C1" if mean < 0 else "NB3-clip" if mean > 0 else "neither method"
    return f"{counts}; all runs recovered, so the mean condition applies, and the mean ({mean:+,.0f} rounds) favors {favors}"


def criteria_rows(m, later):
    """Entry 20's criteria and verdict at the first drift, then the same criteria at each later drift (entry 39)."""
    c1, clip = m["NB3-clip+C1"], m["NB3-clip"]
    first = criteria(m, 0)
    acc = metrics.paired([r["accuracy"] for r in c1["stationary"]], [r["accuracy"] for r in clip["stationary"]])
    rows = []
    for i, start in enumerate([clip["drift"][0]["drift"]] + later):
        v = criteria(m, i)
        d = drift_comparison(c1["drift"], clip["drift"], i)
        where = "" if i == 0 else f" (secondary, drift at {start // 1000}k)"
        rows.append([f"Regret criterion{where}: oracle regret, {start // 1000}k--{(start + REGRET_SPAN) // 1000}k",
                     WORD[v["regret"]], regret_evidence(d)])
        rows.append([f"Recovery criterion{where}: recovery at {start // 1000}k", WORD[v["recovery"]],
                     recovery_evidence(d)])
        if i == 0:
            rows.append(["Stationary guard: last-100k accuracy", WORD[v["stationary"]],
                         f"mean paired difference {100 * acc['mean']:+.2f} pp; the limit is -1 pp"])
            via = " and ".join(name for name, key in (("oracle regret", "regret"), ("recovery", "recovery")) if v[key])
            rows.append(["Pre-registered verdict", WORD[v["pass"]], f"via {via}" if v["pass"] else
                         "the stationary guard fails" if via else "neither the regret nor the recovery criterion holds"])
        else:
            same = all(v[k] == first[k] for k in ("regret", "recovery"))
            rows.append([f"Drift at {start // 1000}k against the first drift (secondary)",
                         "agrees" if same else "disagrees",
                         f"regret criterion {WORD[first['regret']]} at the first drift, {WORD[v['regret']]} here; "
                         f"recovery criterion {WORD[first['recovery']]} at the first drift, {WORD[v['recovery']]} here"])
    return rows


def secondary_rows(m):
    """Entry 39's secondary results for NB3-clip+C1 against NB3-clip."""
    a, b = m["NB3-clip+C1"], m["NB3-clip"]
    rows = []
    for i, r in enumerate(b["drift"][0]["later"], 1):
        start = r["drift"]
        d = drift_comparison(a["drift"], b["drift"], i)
        ra, rb = at_drift(a["drift"], i), at_drift(b["drift"], i)
        rows.append([f"Oracle regret, {start // 1000}k--{(start + REGRET_SPAN) // 1000}k",
                     mean_std([x["regret"] for x in rb], thousands), mean_std([x["regret"] for x in ra], thousands),
                     diff_cell(d["regret"], 1, ",.0f", int((d["regret"]["diffs"] < 0).sum())), p_text(d["regret"]["p"])])
        rows.append([f"Recovery at {start // 1000}k: recovered / not recovered / not learned",
                     counts_text(recovery_summary([x["recovery"] for x in rb])),
                     counts_text(recovery_summary([x["recovery"] for x in ra])),
                     f"C1 better on {d['favor'].count(1)}, tie on {d['favor'].count(0)}, "
                     f"worse on {d['favor'].count(-1)}",
                     "n/a" if d["recovery"] is None else p_text(d["recovery"]["p"])])
    for setting in ("stationary", "drift"):
        va, vb = [x["total_regret"] for x in a[setting]], [x["total_regret"] for x in b[setting]]
        t = metrics.paired(va, vb)
        rows.append([f"Total oracle regret, {setting}", mean_std(vb, thousands), mean_std(va, thousands),
                     diff_cell(t, 1, ",.0f", int((t["diffs"] < 0).sum())), p_text(t["p"])])
    return rows


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else "dev")

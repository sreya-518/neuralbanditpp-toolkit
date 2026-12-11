"""Generate Stage I tables, figure data, plots and report from completed seed runs."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ncb import analysis as A
from ncb import figures as F
from ncb.experiments import DRIFT_PERIOD, EVAL_SEEDS, HORIZON
from ncb.stage1_experiments import (
    ABLATIONS, H_LABELS, LADDER, SCALE_FILE, singles, stage1_core,
    stage1_f7_f9, stage1_singles_c0, stage1_singles_c1,
)

STREAMS = ("C0", "C1")
SEEDS = set(EVAL_SEEDS)
BLOCK = 5_000
BANDITS = ["Banditron", "LinUCB", "LinTS", "LinUCB (10k refresh)", "LinTS (10k refresh)"]
COMMITTEES = ["NB2 (T1)", "NB3 (committee-wide)", "NB2-printed (per model)",
              "NB2-printed (drawn model)", "NB3-printed"]
NEURAL = ["NeuralUCB", "NeuralTS"]
PHASES = ["repro_final", "stage1_core", "stage1_singles_c0", "stage1_singles_c1",
          "stage1_f7_f9", "stage1_g"]
REFERENCES = ["TC", "NB2 (T1)", "NB2-printed (per model)"]
FIELDS = {
    "endpoints": ["stream", "method", "n", "seeds", "metric", "mean", "lo95", "hi95"],
    "paired": ["stream", "method", "reference", "n", "seeds", "mean", "lo95", "hi95", "wins"],
    "recovery": ["stream", "method", "drift", "n", "seeds", "mean", "lo95", "hi95"],
    "components": ["stream", "comparison", "method", "reference", "n", "seeds", "mean", "lo95", "hi95", "wins"],
    "plasticity": ["stream", "loss", "drift", "n", "seeds", "mean", "lo95", "hi95", "wins"],
    "coverage": ["stream", "method", "n", "seeds"],
}
PLOT_FIELDS = ["stream", "method", "round", "n", "mean", "lo95", "hi95"]
LADDER_LABELS = ["L0  NB2 (T1)", "L1  All learn", "L2  Weighted greedy", "L3  Fixed share", "L4  IGW", "L5  TC"]
ABLATION_LABELS = ["F1  No share", "F2  Greedy", "F3  Uniform", "F4  EXP3", "F5  Squared only",
                   "F6  Cross-entropy only", "F7  Per-arm weights", "F8  Unweighted", "F9  Sample member"]
CURVE_METHODS = ["TC", *COMMITTEES, "LinUCB", "Banditron", *NEURAL]


def planned():
    expected = {f"{s}/{m}" for s in STREAMS for m in [*BANDITS, *COMMITTEES, *NEURAL]}
    fn_list = (stage1_core, stage1_singles_c0, stage1_singles_c1, stage1_f7_f9)
    for fn in fn_list:
        expected.update(r.label for r in fn(seeds=(0,))[1])
    from ncb.experiments import EXPERIMENTS
    if "repro_final" in EXPERIMENTS:
        expected.update(r.label for r in EXPERIMENTS["repro_final"](seeds=(0,))[1])
    return expected


def read_runs(results):
    """Read cumulative rewards only. The same trajectory can also be in an aggregate."""
    runs = defaultdict(dict)
    for experiment in PHASES:
        def put(label, seed, arr):
            if seed not in SEEDS or label.split("/")[0] not in STREAMS:
                raise ValueError(f"Unexpected stream or seed in {experiment}: {label}, {seed}")
            if arr.shape != (HORIZON // BLOCK,) or not np.isfinite(arr).all():
                raise ValueError(f"Incomplete final trajectory: {experiment}, {label}, {seed}")
            increments = np.diff(arr, prepend=0)
            if (np.any(increments < 0) or np.any(increments > BLOCK)
                    or not np.array_equal(arr, arr.astype(np.int64))):
                raise ValueError(f"Invalid cumulative rewards: {experiment}, {label}, {seed}")
            if seed in runs[label] and not np.array_equal(arr, runs[label][seed]):
                raise ValueError(f"Conflicting stored results: {label}, {seed}")
            runs[label][seed] = arr
        agg = results / f"{experiment}.npz"
        if agg.exists():
            with np.load(agg) as z:
                for key in z.files:
                    if key.endswith("||cum_reward"):
                        label = key.split("||")[0]
                        for seed, arr in zip(z[label + "||seeds"], z[key], strict=True):
                            put(label, int(seed), arr)
        base = results / "checkpoints" / experiment
        for f in sorted(base.glob("*/*/*.npz")):
            if f.stem.isdecimal():
                label = f.parent.relative_to(base).as_posix()
                with np.load(f) as z:
                    put(label, int(f.stem), z["cum_reward"])
    return runs


def seed_ids(seeds):
    return ",".join(map(str, sorted(seeds)))


def interval(values):
    values = np.asarray(values)
    m = values.mean(axis=0)
    if len(values) == 1:
        return m, None, None
    if len(values) == 10:
        half = 2.262 * values.std(axis=0, ddof=1) / np.sqrt(10)
    else:
        _, half = A.mean_ci(values)
    return m, m - half, m + half


def stats(values, ids):
    m, lo, hi = interval(values)
    return dict(n=len(ids), seeds=seed_ids(ids), mean=float(m),
                lo95=None if lo is None else float(lo), hi95=None if hi is None else float(hi))


def vec(seedmap, fn):
    return [fn(seedmap[s]) for s in sorted(seedmap)]


def regret(reward, t=HORIZON):
    return .93 * t - reward[t // BLOCK - 1]


def acc100k(reward):
    return float(A.last_window_accuracy(reward, BLOCK)[0])


def paired_rows(runs, stream, method, ref, fn=regret):
    a = runs.get(f"{stream}/{method}", {})
    b = runs.get(f"{stream}/{ref}", {})
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return None
    d = np.asarray([fn(a[s]) - fn(b[s]) for s in ids], float)
    return dict(stream=stream, method=method, reference=ref, **stats(d, ids), wins=int((d < 0).sum()))


def summaries(runs, expected):
    tables = {key: [] for key in FIELDS}
    for label in sorted(expected | set(runs)):
        stream, method = label.split("/", 1)
        data = runs.get(label, {})
        tables["coverage"].append(dict(stream=stream, method=method, n=len(data), seeds=seed_ids(data)))
        if not data:
            continue
        for t in (100_000, 500_000, HORIZON):
            tables["endpoints"].append(dict(stream=stream, method=method, metric=f"regret_{t}",
                                            **stats(vec(data, lambda r: regret(r, t)), data)))
        tables["endpoints"].append(dict(stream=stream, method=method, metric="last100k_accuracy_pct",
                                        **stats(vec(data, lambda r: 100 * acc100k(r)), data)))
        if stream == "C1":
            for drift in range(DRIFT_PERIOD, HORIZON, DRIFT_PERIOD):
                values = vec(data, lambda r: A.recovery_time(r, BLOCK, drift, DRIFT_PERIOD)[0])
                tables["recovery"].append(dict(stream=stream, method=method, drift=drift, **stats(values, data)))
        for ref in REFERENCES:
            if ref == method:
                continue
            row = paired_rows(runs, stream, method, ref)
            if row:
                tables["paired"].append(row)
    for stream in STREAMS:
        for method, ref in zip(LADDER[1:], LADDER[:-1]):
            row = paired_rows(runs, stream, method, ref)
            if row:
                tables["components"].append({"comparison": "ladder", **row})
        for name, label in zip(ABLATIONS, ABLATION_LABELS):
            row = paired_rows(runs, stream, name, "TC")
            if row:
                tables["components"].append({"comparison": "ablation", **row, "method": label})
    for loss, stale, reset in (("squared", *H_LABELS[:2]), ("cross-entropy", *H_LABELS[2:])):
        for drift in range(DRIFT_PERIOD, HORIZON, DRIFT_PERIOD):
            def early_regret(r):
                return 93000 - (r[(drift + 100000) // BLOCK - 1] - r[drift // BLOCK - 1])
            row = paired_rows(runs, "C1", stale, reset, early_regret)
            if row:
                row.pop("method")
                row.pop("reference")
                tables["plasticity"].append(dict(loss=loss, drift=drift, **row))
    return tables


def printable(v):
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}"
    return str(v)


def table_md(rows, fields):
    if not rows:
        return "No completed seed pairs or trajectories for this table."
    return "\n".join(["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|",
                      *["| " + " | ".join(printable(r[k]) for k in fields) + " |" for r in rows]])


def latex_escape(value):
    return re.sub(r"([_%&#$])", r"\\\1", printable(value)).replace("—", "---")


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_tables(out, tables):
    for name, rows in tables.items():
        fields = FIELDS[name]
        base = out / f"stage1_{name}"
        write_csv(base.with_suffix(".csv"), rows, fields)
        with base.with_suffix(".tex").open("w") as f:
            f.write(r"\begin{tabular}{" + ("l" * len(fields)) + "}\n" + r"\toprule" + "\n")
            for i, row in enumerate([dict(zip(fields, fields)), *rows]):
                f.write(" & ".join(latex_escape(row[k]) for k in fields) + r" \\" + "\n")
                if i == 0:
                    f.write(r"\midrule" + "\n")
            f.write(r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def hindsight(runs, stream):
    names = list(singles())
    if all(set(runs.get(f"{stream}/{n}", ())) == SEEDS for n in names):
        return min(names, key=lambda n: np.mean(vec(runs[f"{stream}/{n}"], regret)))
    return None


def curve_groups(runs, stream, plasticity):
    if plasticity:
        return [(name, name if name != H_LABELS[0] else "squared, stale") for name in H_LABELS]
    groups = [(m, m) for m in CURVE_METHODS]
    name = hindsight(runs, stream)
    if name:
        groups.append((name, f"{stream} best in hindsight ({name.removeprefix('Single ')})"))
    return groups


def curve_figure(out, runs, figure, streams, accuracy=False, plasticity=False):
    import matplotlib.pyplot as plt
    styles = ["-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", ":"]
    colors = [F.SLOTS[k] for k in [0, 1, 2, 1, 1, 2, 3, 5, 6, 4, 7]]
    if plasticity:
        colors = [F.SLOTS[1], F.SLOTS[1], F.SLOTS[0], F.SLOTS[0]]
        styles = ["-", "--", "-", "--"]
    fig, axes = plt.subplots(1, len(streams), figsize=(7.2, 3.6), squeeze=False, sharey=True)
    plot_rows = []
    handles = {}
    for ax, stream in zip(axes.flat, streams):
        for i, (method, title) in enumerate(curve_groups(runs, stream, plasticity)):
            data = runs.get(f"{stream}/{method}", {})
            if not data:
                continue
            a = np.array(list(data.values()))
            if accuracy:
                every = 20_000
                endpoints = a[:, every // BLOCK - 1::every // BLOCK]
                y = np.diff(endpoints, prepend=np.zeros((len(a), 1)), axis=1) / every * 100
            else:
                every = BLOCK
                y = A.regret_curve(a, BLOCK, .93)
            x = np.arange(1, y.shape[1] + 1) * every
            m, lo, hi = interval(y)
            line, = ax.plot(x, m, label=title, color=colors[i], ls=styles[i])
            handles[title] = line
            if lo is not None:
                ax.fill_between(x, lo, hi, color=colors[i], alpha=0.10, lw=0)
            plot_rows.extend(dict(stream=stream, method=title, round=int(t), n=len(a), mean=float(m[j]),
                                  lo95=None if lo is None else float(lo[j]),
                                  hi95=None if hi is None else float(hi[j])) for j, t in enumerate(x))
        if stream == "C1":
            for t in range(DRIFT_PERIOD, HORIZON, DRIFT_PERIOD):
                ax.axvline(t, color=F.MUTED, lw=.5, alpha=.6)
        ax.set(title=("C0   Stationary" if stream == "C0" else "C1   Label rotations"),
               xlabel="Rounds (millions)", xlim=(0, HORIZON))
        F.millions(ax)
        if not accuracy:
            F.thousands(ax)
    axes.flat[0].set_ylabel("Accuracy in 20,000-round windows (%)" if accuracy else "Cumulative regret (thousands)")
    write_csv(out / f"{figure}.csv", plot_rows, PLOT_FIELDS)
    if plot_rows:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3)
        fig.subplots_adjust(bottom=.33)
        F.save(fig, figure, out)
        return True
    plt.close(fig)
    return False


def bar_figure(out, runs, figure, methods, titles):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True)
    rows = []
    for ax, stream in zip(axes, STREAMS):
        for i, (method, title) in enumerate(zip(methods, titles)):
            d = runs.get(f"{stream}/{method}", {})
            if not d:
                continue
            info = stats(vec(d, regret), d)
            rows.append(dict(stream=stream, method=title, **info))
            err = None if info["lo95"] is None else info["mean"] - info["lo95"]
            ax.barh(i, info["mean"], xerr=err, color=F.SLOTS[0], capsize=2, alpha=.8)
        ax.set(title=stream, xlabel="Final regret (thousands)", yticks=range(len(titles)), yticklabels=titles)
        F.thousands(ax, "x")
    axes[0].invert_yaxis()
    write_csv(out / f"{figure}.csv", rows, ["stream", "method", "n", "seeds", "mean", "lo95", "hi95"])
    if rows:
        fig.tight_layout()
        F.save(fig, figure, out)
        return True
    plt.close(fig)
    return False


def write_figures(out, runs):
    F.set_style()
    settings = [
        ("S1_regret", STREAMS, False, False, "Regret on C0 and C1"),
        ("S2_drift_accuracy", ("C1",), True, False, "Windowed accuracy under label rotations"),
        ("S5_plasticity", ("C1",), True, True, "Windowed accuracy of stale and reinitialized members"),
    ]
    index = {}
    for name, streams, acc, plast, caption in settings:
        if curve_figure(out, runs, name, streams, acc, plast):
            index[name] = caption
    for name, methods, titles, caption in [
            ("S3_ladder", LADDER, LADDER_LABELS, "Regret across the committee ladder"),
            ("S4_ablations", ["TC", *ABLATIONS], ["TC", *ABLATION_LABELS], "Regret after removing each TC component")]:
        if bar_figure(out, runs, name, methods, titles):
            index[name] = caption
    return index


def headline(runs, expected):
    comparators = set(BANDITS + COMMITTEES + NEURAL + ["NB2-literal", "NB3-literal", "NB1-literal h=25 lr=1",
                                                       "NB2-plain", "NB3-plain"])
    comparators.update(l.split("/", 1)[1] for l in expected if "/NB1-printed" in l or "/Single h=" in l)
    comparisons = []
    for s in STREAMS:
        for name in sorted(comparators):
            row = paired_rows(runs, s, "TC", name)
            if row is None:
                row = dict(stream=s, method="TC", reference=name, n=0, seeds="", mean=None,
                           lo95=None, hi95=None, wins=0)
            row["verdict"] = "incomplete" if row["n"] != 10 else "pass" if row["hi95"] < 0 else "fail"
            comparisons.append(row)
    failures = [r for r in comparisons if r["verdict"] == "fail"]
    incomplete = [r for r in comparisons if r["verdict"] == "incomplete"]
    if failures:
        names = ", ".join(f'{r["stream"]} vs {r["reference"]}' for r in failures)
        verdict = "no"
        sentence = "No. The ten-seed paired interval does not establish a TC advantage for " + names + "."
    elif incomplete:
        verdict = "incomplete"
        sentence = "Undetermined. The available ten-seed comparisons are insufficient for the two-stream claim."
    else:
        verdict = "yes"
        sentence = "Yes. TC has lower final regret in every specified comparison on both streams, with each paired 95% interval below zero."
    sentence += (f" {len(comparisons)-len(incomplete)} of {len(comparisons)} matched ten-seed comparisons are available. "
                 "Comparators include the original readings, sensitivity rows, individual learners, and linear, neural and Banditron baselines.")
    return dict(verdict=verdict, text=sentence, comparisons=comparisons)


def group_h_text(rows):
    late = [r for r in rows if r["loss"] == "squared" and r["drift"] >= 1_500_000]
    if len(late) != 2 or any(r["n"] != 10 for r in late):
        return "The two late-drift comparisons lack complete ten-seed pairs. Loss of plasticity remains undetermined."
    if all(r["lo95"] > 0 for r in late):
        return ("Across both late drifts, stale squared-error members earned fewer rewards in the first 100,000 "
                "rounds than freshly initialized ones, with both paired intervals above zero for excess regret. "
                "This supports impaired relearning on this stream.")
    if all(r["hi95"] < 0 for r in late):
        return ("The stale squared-error network earned more early post-drift rewards than reinitialization on both "
                "late drifts. This comparison gives no evidence for impaired relearning.")
    return ("The late-drift paired intervals do not show a consistent excess of early regret for stale squared-error networks. "
            "The plasticity hypothesis has mixed or inconclusive support on this stream.")


def execution_notes(state):
    notes = []
    decisions = state / "DECISIONS.md"
    if decisions.exists():
        notes.extend(line.strip() for line in decisions.read_text().splitlines()
                     if re.search(r"\bcut(?:s|ting)?\b", line, re.I))
    queue = state / "queue.log"
    if queue.exists():
        notes.extend(line.strip() for line in queue.read_text().splitlines()
                     if "stage1_" in line and re.search(r"exit=(?:-|[1-9])", line))
    return notes


def report(base, out, tables, heading, figures, expected, notes):
    saved = tables["coverage"]
    complete = sum(r["n"] == 10 for r in saved)
    lines = ["# Tracking committee on the Figure 1 streams", "", heading["text"], "",
             f"{complete} of {len(expected)} planned stream–method rows have ten completed seeds. "
             "Tables report the seed count and IDs for every estimate. Intervals use the Student t distribution over independent seeds. "
             "The one-seed rows have no interval. Regret uses 0.93 times elapsed rounds minus cumulative observed rewards.", ""]
    if SCALE_FILE.exists():
        freeze = json.loads(SCALE_FILE.read_text())
        lines += [f"The diagonal neural scale was {freeze['nu']['ucb']:g} for UCB and {freeze['nu']['ts']:g} for Thompson sampling. "
                  f"The recorded decision source was {freeze['source']}.", ""]
    else:
        lines += ["The diagonal neural exploration scales have no frozen selection in this snapshot.", ""]
    lines += ["## Committee ladder and ablations", "",
              "L1 lets all members train on the chosen arm. L2 pools predictions using exponential weights derived from every member’s loss. "
              "L3 introduces fixed share. L4 introduces inverse-gap exploration. L5 adds the cross-entropy networks. "
              "The ladder table gives the paired change in regret from each preceding rung. For ablations, positive change means removing or replacing the component increased regret. "
              "F4 changes member selection and feedback together and switches IGW to uniform arm exploration. "
              "Its difference therefore estimates their joint effect. F5 uses exactly L4’s trajectories.", ""]
    component_rows = tables["components"]
    for stream in STREAMS:
        complete_ladder = [r for r in component_rows if r["stream"] == stream and r["comparison"] == "ladder" and r["n"] == 10]
        if complete_ladder:
            text = ", ".join(f'{r["method"]} {r["mean"]:+,.0f}' for r in complete_ladder)
            lines += [f"{stream} paired changes in final regret across completed rungs were {text}.", ""]
        ablated = [r for r in component_rows if r["stream"] == stream and r["comparison"] == "ablation" and r["n"] == 10]
        if ablated:
            increased = [r["method"] for r in ablated if r["lo95"] > 0]
            decreased = [r["method"] for r in ablated if r["hi95"] < 0]
            lines += [f"{stream} ablations with increased regret and a paired interval excluding zero: {', '.join(increased) or 'none'}. "
                      f"Ablations with decreased regret by the same criterion: {', '.join(decreased) or 'none'}.", ""]
    lines += [table_md(component_rows, FIELDS["components"]), "",
              "## Loss of plasticity", "", group_h_text(tables["plasticity"]), "",
              "Each row compares the same 100-unit network kept across drift with an identical configuration restarted at the known drift. "
              "Positive differences mean more regret for the stale member over the first 100,000 rounds after the given rotation. "
              "The C1 squared-error stale trajectory is shared with the single h=100, learning-step 1 baseline.", "",
              table_md(tables["plasticity"], FIELDS["plasticity"]), "",
              "## Figures", ""]
    for name, desc in figures.items():
        lines += [f"- {desc}. [PDF](../paper_materials/{name}.pdf) · [PNG](../paper_materials/{name}.png) · [plotted data](../paper_materials/{name}.csv)"]
    if not figures:
        lines += ["No completed trajectories available to plot."]
    lines += ["", "Bands and whiskers show 95% t intervals across the available seeds. Figures select the best single in hindsight "
              "separately for each stream only after all 15 candidates have ten complete runs. Vertical lines mark label rotations.", "",
              "## Regret, accuracy and recovery", "", "Regret is measured at 100,000, 500,000 and 2,500,000 rounds. "
              "Accuracy is a percentage over the final 100,000 rounds. Recovery is the end of the first 5,000-round block whose "
              "accuracy reaches 95% of that seed’s preceding 100,000-round mean, censored at 500,000 rounds.", "",
              table_md(tables["endpoints"], FIELDS["endpoints"]), "",
              table_md(tables["recovery"], FIELDS["recovery"]), "",
              "## Paired endpoint comparisons", "", "Differences are method minus reference. A win means strictly lower regret on the same seed.", "",
              table_md(tables["paired"], FIELDS["paired"]), "", "## Coverage", "",
              "A zero indicates no completed trajectory in the source files at report generation. The listed seeds refer to complete 2.5-million-round runs.", "",
              table_md(saved, FIELDS["coverage"]), ""]
    if notes:
        lines += ["## Execution decisions and stopped runs", "", *[f"- {line}" for line in notes], ""]
    base.mkdir(parents=True, exist_ok=True)
    (base / "REPORT_stage1.md").write_text("\n".join(lines))


def package(path, materials, report_dir, figures):
    files = [report_dir / "REPORT_stage1.md"]
    files.extend(sorted(materials.glob("stage1_*")))
    for name in figures:
        files.extend(materials / f"{name}.{ext}" for ext in ("pdf", "png", "csv"))
    if SCALE_FILE.exists():
        files.append(SCALE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with ZipFile(partial, "w", ZIP_DEFLATED) as archive:
        for item in files:
            folder = "reports" if item.parent == report_dir else "configs" if item == SCALE_FILE else "paper_materials"
            archive.write(item, f"{folder}/{item.name}")
    with ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt Stage I archive {partial}")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "paper_materials")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--state", type=Path, default=Path.home() / "overnight")
    parser.add_argument("--zip", type=Path, help="export the report, numerical tables and plotted data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = planned()
    runs = read_runs(args.results)
    tables = summaries(runs, expected)
    write_tables(args.output, tables)
    heading = headline(runs, expected)
    figures = write_figures(args.output, runs)
    notes = execution_notes(args.state)
    report(args.reports, args.output, tables, heading, figures, expected, notes)
    data = dict(headline=heading, tables=tables, figures=figures, plasticity=group_h_text(tables["plasticity"]),
                best_single_hindsight={s: hindsight(runs, s) for s in STREAMS}, execution_notes=notes)
    (args.output / "stage1_numbers.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if args.zip:
        package(args.zip, args.output, args.reports, figures)
    print(heading["text"])


if __name__ == "__main__":
    main()

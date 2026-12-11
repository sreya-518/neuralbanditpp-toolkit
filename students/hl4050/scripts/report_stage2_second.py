"""Generate the second-attempt report from the diagnosis, sequential gate and held-out logs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import report_stage2 as prior
from stage2_control import ROOT, total

MATERIAL = ROOT / "paper_materials"
REPORT = ROOT / "reports/REPORT_stage2_second_attempt.md"
CONFIRM = "stage2_second_confirm"
ABLATIONS = ["No recall", "Configuration 5"]
SECTION = "\n## Second development gate\n"
NAMES = ["V1", "V2", "V3", "V1, P = 5,000"]


def load_confirmation():
    runs = prior.read_runs(unblind=True)
    base = ROOT / "results/checkpoints" / CONFIRM
    for path in sorted(base.glob("*/*/*.npz")):
        stream, method, file = path.relative_to(base).parts
        seed = int(path.stem)
        if seed not in prior.SEEDS or stream not in prior.STREAMS or method not in ["SnapBack", *ABLATIONS]:
            raise ValueError(f"Unexpected confirmation file {path}")
        if method in ABLATIONS and stream not in ("C2", "C3"):
            raise ValueError(f"Ablation stream is outside preregistration: {path}")
        horizon = 2_500_000 if stream in ("C0", "C1") else 2_000_000
        cadence = 5000 if stream in ("C0", "C1") else 1000
        with np.load(path) as z:
            row = dict(z)
        valid = row["seg_start"] >= 0
        if (row["cum_reward"].shape != (horizon // cadence,) or row["seg_start"][0] != 0 or
            row["seg_end"][valid][-1] != horizon or
            not np.array_equal(row["seg_start"][valid][1:], row["seg_end"][valid][:-1]) or
            row["cum_reward"][-1] != row["seg_reward"][valid].sum()):
            raise ValueError(f"Incomplete checkpoint {path}")
        runs[stream, method][seed] = row
    return runs


def load_gate():
    path = ROOT / "logs/snapback_tuning_second.csv"
    if not path.exists():
        return []
    with path.open() as f:
        raw = list(csv.DictReader(f))
    rows = []
    for i, record in enumerate(raw):
        if i >= len(NAMES) or int(record["configuration"]) != i + 1 or int(record["P"]) != (5000 if i == 3 else 10000):
            raise ValueError("Unexpected candidate identity or write period in the gate log")
        closure = float(record["H1_gap_closed"])
        ratio = float(record["H2_regret_ratio"])
        passed = [record[k].lower() in ("true", "1") for k in ("H1_pass", "H2_pass")]
        if passed != [closure >= .5, ratio <= 1.02] or i >= len(NAMES):
            raise ValueError("Seeding or threshold inconsistency in the development log")
        c0_recalls = 0
        for seed in range(3):
            path = ROOT / f"results/checkpoints/stage2_second_gate_{i+1}/C0/SnapBack/{seed}.npz"
            with np.load(path) as z:
                c0_recalls += int(z["recalls"].sum())
        rows.append(dict(variant=NAMES[i], H1_gap_closed=closure, H2_regret_ratio=ratio,
                         H1_pass=passed[0], H2_pass=passed[1], C0_recalls=c0_recalls,
                         C3_recalls=int(record["recalls"]), C3_wrong_recalls=int(record["wrong_recalls"]),
                         C3_unrecognized=int(record["unrecognized"])))
    if any(r["H1_pass"] and r["H2_pass"] for r in rows[:-1]):
        raise ValueError("Subsequent run after first passing gate")
    return rows


def plot_visits(work, segments):
    """Keep intervals at all estimable visits even when the last has one seed."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with (work / "stage2_visits.csv").open() as f:
        data = list(csv.DictReader(f))
    streams = sorted({r["stream"] for r in data})
    methods = sorted({r["method"] for r in data})
    prior.F.set_style()
    fig, axes = plt.subplots(1, len(streams), figsize=(3.2 * len(streams), 3.1),
                             squeeze=False, layout="constrained")
    handles = {}
    notes = []
    for ax, stream in zip(axes[0], streams):
        for i, method in enumerate(methods):
            series = sorted((r for r in data if r["method"] == method and r["stream"] == stream),
                            key=lambda r: int(r["visit"]))
            if not series:
                continue
            visits = [int(r["visit"]) for r in series]
            color = prior.F.SLOTS[i % len(prior.F.SLOTS)]
            line, = ax.plot(visits, [float(r["mean"]) for r in series], label=method, color=color,
                            linestyle=("-", "--", ":")[i // len(prior.F.SLOTS) % 3])
            handles[method] = line
            lo = [float(r["lo95"]) if r["lo95"] else np.nan for r in series]
            hi = [float(r["hi95"]) if r["hi95"] else np.nan for r in series]
            ax.fill_between(visits, lo, hi, color=color, alpha=.10, linewidth=0)
        ax.set(title=stream, xlabel="Regime visit number", ylabel="Regret per segment")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        tc = [r for r in segments if r["stream"] == stream and r["method"] == "TC"]
        if tc:
            last = max(r["visit"] for r in tc)
            terminal = [r for r in tc if r["visit"] == last]
            n = len({r["seed"] for r in terminal})
            desc = f"{stream} visit {last} has {n} seed" + ("" if n == 1 else "s")
            if len(terminal) == 1:
                length = terminal[0]["end"] - terminal[0]["start"]
                desc += f" and a {length:,}-round segment"
            notes.append(desc)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=min(5, len(handles)))
    for ext in ("pdf", "png"):
        fig.savefig(work / f"stage2_visits.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return ("Mean segment regret by regime visit, with seed-level 95% intervals where estimable. "
            + ". ".join(notes)
            + ". Shorter final segments have fewer opportunities to incur regret")


def archive_tables(runs, confirmation, work):
    # The original reporting functions read their output directory and ablation
    # list from module settings. Isolate their writes and reuse their estimands.
    prior.MATERIAL = work
    prior.ABLATIONS = ABLATIONS
    tables = prior.summaries(runs, "passed" if confirmation else "failed")
    figures = {}
    if confirmation:
        tables["coverage"] = [r for r in tables["coverage"]
                              if r["method"] not in ABLATIONS or r["stream"] in ("C2", "C3")]
        for name, rows in tables.items():
            prior.write_table(name, prior.FIELDS[name], rows)
        # A partial confirmation can miss seed 10. The original plotter also
        # offers a first-attempt development trace, which belongs to the old report.
        figures = prior.figures(runs, tables)
        if "stage2_visits" in figures:
            figures["stage2_visits"] = plot_visits(work, tables["segments"])
        if "stage2_ablations" in figures:
            figures["stage2_ablations"] = ("Total regret for the no-recall and original configuration 5 "
                                          "comparisons minus frozen SnapBack, paired by seed")
        weights = []
        for stream in ("C2", "C3", "C4"):
            row = runs.get((stream, "SnapBack"), {}).get(10)
            if row:
                weights.extend(prior.first_return_weights(row, stream, 10, "confirmation", CONFIRM))
        if weights:
            import matplotlib.pyplot as plt
            fig = prior.weight_panels(weights, "Stored weights after the first return · seed 10")
            for axis in fig.axes:
                axis.set_ylabel("Stored weight")
            for ext in ("pdf", "png"):
                fig.savefig(work / ("stage2_weights." + ext), dpi=180, bbox_inches="tight")
            plt.close(fig)
            figures["stage2_weights"] = ("Stored live and snapshot weights after the first return on seed 10. "
                "Snapshots vote only while a snapshot leads. Otherwise the live weights are renormalized for the vote")
            prior.write_table("weights", list(weights[0]), weights)
        else:
            figures.pop("stage2_weights", None)
    else:
        prior.write_table("hypotheses", prior.FIELDS["hypotheses"], tables["hypotheses"])
    for path in sorted(work.iterdir()):
        if path.stem == "stage2_weights" and "stage2_weights" not in figures:
            continue
        shutil.copyfile(path, MATERIAL / path.name.replace("stage2_", "stage2_second_", 1))
    return tables, {k.replace("stage2_", "stage2_second_", 1): v for k, v in figures.items()}


def ablation_effects(runs):
    effects = []
    for stream in ("C2", "C3"):
        full = runs[stream, "SnapBack"]
        for method in ABLATIONS:
            comparison = runs[stream, method]
            ids = sorted(full.keys() & comparison.keys())
            if not ids:
                continue
            difference = np.array([total(comparison[s]) - total(full[s]) for s in ids])
            mean, lo, hi = prior.estimate(difference)
            effects.append(dict(stream=stream, method=method, n=len(ids), mean=mean, lo95=lo,
                                hi95=hi, frozen_wins=int(sum(difference > 0)), ties=int(sum(difference == 0))))
    return effects


def build(allow_partial=False):
    if not REPORT.is_file():
        raise ValueError("Complete the numerical S1 diagnosis before building the report")
    diagnosis = REPORT.read_text().split(SECTION)[0].rstrip()
    gate = load_gate()
    passed = next((r for r in gate if r["H1_pass"] and r["H2_pass"]), None)
    status = "pass" if passed else "fail" if len(gate) == 4 else "incomplete"
    if status == "incomplete" and not allow_partial:
        raise ValueError("Development gate is still in progress")
    if passed and not (ROOT / "docs/PREREGISTRATION_stage2_second.md").exists():
        raise ValueError("Missing second-attempt preregistration")
    runs = load_confirmation() if passed else defaultdict(dict)
    planned = [(stream, "SnapBack") for stream in prior.STREAMS]
    planned.extend((stream, method) for stream in ("C2", "C3") for method in ABLATIONS)
    incomplete = {f"{stream}/{method}": sorted(prior.SEEDS - runs[stream, method].keys())
                  for stream, method in planned if passed and set(runs[stream, method]) != prior.SEEDS}
    if incomplete and not allow_partial:
        raise ValueError(f"Confirmation missing seeds: {incomplete}")
    with TemporaryDirectory() as scratch:
        tables, figures = archive_tables(runs, bool(passed), Path(scratch))
        if gate:
            prior.write_table("gate", list(gate[0]), gate)
            for ext in ("csv", "tex"):
                shutil.copyfile(Path(scratch) / f"stage2_gate.{ext}", MATERIAL / f"stage2_second_gate.{ext}")
        with (MATERIAL / "stage2_second_diagnosis.csv").open() as f:
            diagnosis_rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        cols = ("seed", "share_cost", "vote_cost", "recall_cost", "history_residual", "total_excess")
        diagnostic_table = [{k: int(row[k]) for k in cols} for row in diagnosis_rows]
        prior.write_table("diagnosis_components", cols, diagnostic_table)
        for ext in ("csv", "tex"):
            shutil.copyfile(Path(scratch) / f"stage2_diagnosis_components.{ext}", MATERIAL / f"stage2_second_diagnosis_components.{ext}")
    effects = ablation_effects(runs) if passed else []
    hrows = tables["hypotheses"]
    outcomes = {}
    for h in prior.HYPOTHESES:
        parts = [r["outcome"] for r in hrows if r["hypothesis"] == h]
        outcomes[h] = "fail" if "fail" in parts else "pass" if all(x == "pass" for x in parts) else "untested"
    if passed and "untested" in outcomes.values() and not allow_partial:
        raise ValueError("Confirmation is still in progress")
    lines = [SECTION.strip(), "",
             "This is a second attempt after the first development gate failed. The same three development seeds (0–2) informed both attempts. Results from these seeds measure development performance.",
             "", "All variants use 30 live members, eight snapshot slots, a 30-round recall streak, a two-thirds reward threshold, a 2% write-skip improvement threshold, a 512-context distance window and the original calibrated distance threshold. The first three use a 10,000-round write period.", "",
             "- **V1** includes snapshot votes only when a snapshot holds or ties for the highest weight. Every active snapshot still receives a loss and a weight update every round. The original recall rule and the S1 leader counter resolve live/snapshot ties in favor of the live member.",
             "- **V2** applies the V1 vote rule and directs fixed-share redistribution to live members. A newly inserted snapshot enters at the usual floor.",
             "- **V3** applies the V1 vote rule and requires a snapshot to differ from its live source by more than the write-distance threshold before recall.",
             "- The fourth candidate repeats V1 with a 5,000-round write period.", "",
             "H1 requires at least 50% of the TC-to-oracle regret gap closed on C3 returns. H2 requires stationary C0 total regret at most 1.02 times TC’s. Both use ratios of sums across the three seeds.",
             "", "| Candidate in testing order | C3 gap closed | C0 regret / TC | C0 recalls | C3 recalls | H1 | H2 |",
             "|---|---:|---:|---:|---:|---|---|"]
    for row in gate:
        lines.append(f"| {row['variant']} | {row['H1_gap_closed']:.2%} | {row['H2_regret_ratio']:.6f} | "
                     f"{row['C0_recalls']:,} | {row['C3_recalls']:,} | {'pass' if row['H1_pass'] else 'fail'} | {'pass' if row['H2_pass'] else 'fail'} |")
    lines += ["", "[Full-precision gate results and regret totals](../logs/snapback_tuning_second.csv)", ""]
    if passed:
        lines += [f"**{passed['variant']} passed G1.** Testing stopped at that candidate. Its frozen design and analysis precede the held-out runs. [Confirmation preregistration](../docs/PREREGISTRATION_stage2_second.md)", "",
                  "## Held-out confirmation", "", "Seeds 10–19 share the stored baseline and oracle trajectories from the first study. Covertype regret uses 0.93 times elapsed rounds minus observed rewards. Positive paired margins favor the frozen method. For H1 the margin is the regret saved over TC minus half the oracle gap. For H2 it is 1.02 times TC regret minus the frozen method’s regret. H3 uses TC minus the method on returns. H4 uses the lower-mean discounted comparator minus the method on all rounds. Intervals are two-sided 95% Student t intervals across paired seeds. Each verdict applies the prespecified mean threshold.", "",
                  "| Hypothesis | Stream | Comparator | Pairs | Mean margin [95% interval] | Seed wins | Ratio | Result |", "|---|---|---|---:|---:|---:|---:|---|"]
        for r in hrows:
            fmt = lambda x: "—" if x is None else f"{x:,.1f}"
            ratio = "—" if r["ratio"] is None else f"{r['ratio']:.5f}"
            lines.append(f"| {r['hypothesis']} | {r['stream']} | {r['comparator']} | {r['n']} | {fmt(r['mean_margin'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}] | {r['wins']}/{r['n']} | {ratio} | {r['outcome']} |")
        lines += ["", "Across required streams, " + ", ".join(f"{h} {v}" for h, v in outcomes.items()) + ".", "",
                  "## Ablations and behavior on returns", ""]
        if effects:
            lines += ["Differences below subtract the frozen method’s total regret from the comparison’s on the same seed. Positive values favor the frozen method. The no-recall comparison measures the contribution of restoring members with the frozen voting rule. The configuration 5 comparison measures the combined effect of all rules changed by the selected variant.", "",
                      "| Stream | Comparison | Mean extra regret [paired 95% interval] | Frozen method wins |",
                      "|---|---|---:|---:|"]
            for e in effects:
                ci = "—" if e["lo95"] is None else f"{e['lo95']:+,.0f}, {e['hi95']:+,.0f}"
                lines.append(f"| {e['stream']} | {e['method']} | {e['mean']:+,.0f} [{ci}] | {e['frozen_wins']}/{e['n']} |")
            lines.append("")
        for name, desc in figures.items():
            lines += [f"{desc}. [PDF](../paper_materials/{name}.pdf) · [PNG](../paper_materials/{name}.png) · [Plotted values](../paper_materials/{name}.csv)", ""]
        links = {"totals":"Total and revisited regret", "segments":"Per-seed segment outcomes", "gaps":"Oracle-gap closure",
                 "memory":"Recognition and memory counts", "recalls":"Recall events", "coverage":"Completed seed counts"}
        lines += [f"[{desc}](../paper_materials/stage2_second_{name}.csv)" for name,desc in links.items()]
    elif status == "fail":
        # Summarize each constraint separately so a failure is interpretable
        # even when a different policy comes closest to each threshold.
        viable = [r for r in gate if r["H2_pass"]]
        if viable:
            best = max(viable, key=lambda r: r["H1_gap_closed"])
            limit = f"Among candidates within the stationary budget, {best['variant']} closed the most of the return gap ({best['H1_gap_closed']:.2%})."
        else:
            nearest = min(gate, key=lambda r: r["H2_regret_ratio"])
            limit = f"Every candidate exceeded the C0 budget. The smallest stationary ratio was {nearest['H2_regret_ratio']:.6f} for {nearest['variant']}."
        components = {k: int(sum(r[k] for r in diagnosis_rows)) for k in ("vote_cost", "recall_cost", "share_cost", "history_residual")}
        lines += [limit, "",
                  f"In the original stationary replay, the direct snapshot-vote contribution was {components['vote_cost']:+,d} errors, "
                  f"recall contributed {components['recall_cost']:+,d}, and share redistribution contributed {components['share_cost']:+,d}. "
                  f"The history and interaction residual was {components['history_residual']:+,d}. "
                  "These conditional effects depend on the plays the original policy actually observed. The gate measures performance after each changed policy chooses its own actions.", ""]
        lines += ["**G1 failed for all four candidates.** The protocol stopped before held-out efficacy runs. Confirmation hypotheses H1–H4 remain untested on seeds 10–19."]
    else:
        lines += ["**G1 was incomplete at the packaging cutoff.** Confirmation hypotheses H1–H4 remain untested."]
    if incomplete:
        lines += ["", "The packaging cutoff left the following confirmation seeds unfinished.", ""]
        lines.extend(f"- {cohort} · missing seeds {', '.join(map(str, missing))}" for cohort, missing in incomplete.items())
    lines += ["", "[Paired hypothesis table](../paper_materials/stage2_second_hypotheses.csv)"]
    REPORT.write_text(diagnosis + "\n\n" + "\n".join(lines) + "\n")
    numbers = dict(gate_status=status, gate=gate, first_pass=passed, hypotheses=hrows, outcomes=outcomes,
                   totals=tables["totals"], gaps=tables["gaps"], figures=figures,
                   diagnosis=diagnosis_rows, ablations=effects, missing_confirmation=incomplete)
    (MATERIAL / "stage2_second_numbers.json").write_text(json.dumps(numbers, indent=2, allow_nan=False) + "\n")
    return numbers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true", help="for the specified packaging cutoff")
    print(build(parser.parse_args().allow_partial)["gate_status"])

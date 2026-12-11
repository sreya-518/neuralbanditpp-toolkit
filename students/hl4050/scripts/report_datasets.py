"""Build the dataset report from the follow-up aggregates and per-seed checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from report_stage1 import A, F, ROOT, interval, latex_escape, seed_ids, write_csv

STREAMS = ("stationary", "rotation")
TC = "TC"
VARIANT = "F7 per arm"
# Colour follows the learner family. Line styles distinguish its variants.
STYLES = {
    TC: ("TC", 0, "-"),
    VARIANT: ("TC, per-arm weights (F7)", 0, "--"),
    "NB2-printed (drawn model)": ("NB2-printed (drawn model)", 1, "--"),
    "NB3-printed": ("NB3-printed", 2, "--"),
    "NB2 (T1)": ("NB2 (T1)", 1, "-"),
    "NB3 (committee-wide)": ("NB3 (committee-wide)", 2, "-"),
    "LinUCB": ("LinUCB", 3, "-."),
    "LinTS": ("Linear Thompson sampling", 4, ":"),
    "Banditron": ("Banditron", 5, "-"),
    "NeuralUCB": ("NeuralUCB", 6, "-."),
    "NeuralTS": ("Neural Thompson sampling", 7, ":"),
}
HORIZON, BLOCK, PERIOD, WINDOW = 1_000_000, 5_000, 200_000, 100_000
DRIFTS = tuple(range(PERIOD, HORIZON, PERIOD))
SEEDS = set(range(10, 20))


def read_dataset(results, dataset):
    """Validate stored rewards and reconcile any overlapping aggregate/checkpoint data."""
    base = f"followup_{dataset}"
    runs = defaultdict(dict)

    def register(label, seed, rewards):
        stream, method = label.split("/")
        if stream not in STREAMS or method not in STYLES or seed not in SEEDS:
            raise ValueError(f"Unexpected follow-up run {base}/{label}/{seed}")
        if rewards.shape != (HORIZON // BLOCK,) or not np.isfinite(rewards).all():
            raise ValueError(f"Incomplete trajectory {base}/{label}/{seed}")
        increments = np.diff(rewards.astype(float), prepend=0)
        if np.any((increments < 0) | (increments > BLOCK) | (increments != np.floor(increments))):
            raise ValueError(f"Invalid cumulative rewards {base}/{label}/{seed}")
        existing = runs[stream, method]
        if seed in existing and not np.array_equal(existing[seed], rewards):
            raise ValueError(f"Conflicting rewards {base}/{label}/{seed}")
        existing[seed] = rewards

    aggregate = results / f"{base}.npz"
    if aggregate.exists():
        with np.load(aggregate) as archive:
            for key in archive.files:
                if key.endswith("||cum_reward"):
                    label = key.split("||")[0]
                    seeds = archive[label + "||seeds"]
                    if len(set(seeds)) != len(seeds):
                        raise ValueError(f"Duplicate seeds in {base}/{label}")
                    for seed, rewards in zip(seeds, archive[key], strict=True):
                        register(label, int(seed), rewards)
    checkpoints = results / "checkpoints" / base
    for path in sorted(checkpoints.glob("*/*/*.npz")):
        with np.load(path) as archive:
            register(path.parent.relative_to(checkpoints).as_posix(), int(path.stem), archive["cum_reward"])
    return runs


def estimate(values, prefix=""):
    if len(values) == 0:
        m = lo = hi = None
    else:
        m, lo, hi = interval(np.asarray(values))
    return {prefix + key: float(value) if value is not None else None
            for key, value in (("mean", m), ("lo95", lo), ("hi95", hi))}


def summaries(datasets, all_runs):
    endpoints, paired, recovery, hypotheses = [], [], [], []
    for dataset in datasets:
        runs = all_runs[dataset]
        for stream in STREAMS:
            reference = runs[stream, TC]
            comparisons = []
            for method in STYLES:
                data = runs[stream, method]
                seeds = sorted(data)
                group = dict(dataset=dataset, stream=stream, method=method)
                cohort = dict(n=len(seeds), seeds=seed_ids(seeds))
                rewards = np.array([data[s] for s in seeds]).reshape(len(seeds), HORIZON // BLOCK)
                endpoints.append({**group, **cohort,
                                  **estimate(A.final_regret(rewards, BLOCK), "regret_"),
                                  **estimate(100 * A.last_window_accuracy(rewards, BLOCK), "accuracy_pct_")})
                if method != TC:
                    ids = sorted(data.keys() & reference.keys())
                    # Difference in regret, method minus TC, equals TC reward minus method reward.
                    delta = np.array([int(reference[s][-1]) - int(data[s][-1]) for s in ids])
                    diff = estimate(delta)
                    verdict = ("outside hypothesis" if method == VARIANT else
                               "incomplete" if len(ids) != len(SEEDS) else
                               "pass" if diff["lo95"] > 0 else "fail")
                    row = dict(**group, reference=TC, n=len(ids), seeds=seed_ids(ids), **diff,
                               method_wins=int(np.sum(delta < 0)), tc_wins=int(np.sum(delta > 0)),
                               ties=int(np.sum(delta == 0)), tc_hypothesis=verdict)
                    paired.append(row)
                    if method != VARIANT:
                        comparisons.append(row)
                if stream == "rotation":
                    block_hits = np.diff(rewards.astype(np.int64), axis=1, prepend=0)
                    for drift in DRIFTS:
                        index = drift // BLOCK
                        pre_hits = block_hits[:, index - WINDOW // BLOCK:index].sum(axis=1)
                        post_hits = block_hits[:, index:index + PERIOD // BLOCK]
                        # Exact 95% threshold, including equality at an end-of-block tie.
                        qualifies = 100 * WINDOW * post_hits >= 95 * BLOCK * pre_hits[:, None]
                        reached = qualifies.any(axis=1)
                        times = np.where(reached, (qualifies.argmax(axis=1) + 1) * BLOCK, PERIOD)
                        recovery.append(dict(**group, drift_round=drift, **cohort, **estimate(times),
                                             reached=int(sum(reached)), censored=len(seeds) - int(sum(reached))))
            failed = [r["method"] for r in comparisons if r["tc_hypothesis"] == "fail"]
            incomplete = [r["method"] for r in comparisons if r["tc_hypothesis"] == "incomplete"]
            hypotheses.append(dict(dataset=dataset, stream=stream,
                                   verdict="fail" if failed else "incomplete" if incomplete else "pass",
                                   passed=sum(r["tc_hypothesis"] == "pass" for r in comparisons),
                                   planned=len(comparisons), failed=failed, incomplete=incomplete))
    return dict(hypotheses=hypotheses, endpoints=endpoints, paired=paired, recovery=recovery)


def draw_curves(out, datasets, all_runs):
    from matplotlib import pyplot as plt
    F.set_style()
    fig, axes = plt.subplots(len(datasets), 2, figsize=(8.3, 6.4), squeeze=False, sharex=True, sharey="row")
    times = np.arange(0, HORIZON + 1, BLOCK)
    handles, rows = {}, []
    for ds, pair in zip(datasets, axes):
        row_max = 0.0
        for ax, stream in zip(pair, STREAMS):
            for method, (label, slot, style) in STYLES.items():
                data = all_runs[ds][stream, method]
                if not data:
                    continue
                ys = A.regret_curve(np.array([data[s] for s in sorted(data)]), BLOCK)
                ys = np.pad(ys, ((0, 0), (1, 0)))
                mean, lo, hi = interval(ys)
                row_max = max(row_max, float(np.max(hi if hi is not None else mean)))
                color = F.SLOTS[slot]
                line, = ax.plot(times, mean, color=color, linestyle=style, linewidth=1.5 if method == TC else 1,
                                zorder=4 if method == TC else 2, label=label)
                handles[method] = line
                if lo is not None:
                    ax.fill_between(times, lo, hi, color=color, alpha=.11, lw=0)
                rows.extend(dict(dataset=ds, stream=stream, method=method, round=int(t), n=len(data),
                                 mean=float(mean[i]), lo95=float(lo[i]) if lo is not None else None,
                                 hi95=float(hi[i]) if hi is not None else None) for i, t in enumerate(times))
            ax.set(title=f"{ds.capitalize()} · {'stationary' if stream == 'stationary' else 'label rotations'}",
                   xlim=(0, HORIZON), xticks=np.arange(0, HORIZON + 1, PERIOD))
            if stream == "rotation":
                for drift in DRIFTS:
                    ax.axvline(drift, color=F.MUTED, lw=.6, alpha=.65, linestyle=":", zorder=0)
            F.millions(ax)
            F.thousands(ax)
        pair[0].set_ylim(0, max(1.0, 1.04 * row_max))
        pair[0].set_ylabel("Cumulative regret (thousands)")
    for ax in axes[-1]:
        ax.set_xlabel("Rounds (millions)")
    ordered = [handles[m] for m in STYLES if m in handles]
    fig.legend(handles=ordered, loc="lower center", ncol=4, bbox_to_anchor=(.5, .01))
    fig.subplots_adjust(left=.09, right=.98, top=.95, bottom=.21, wspace=.12, hspace=.26)
    F.save(fig, "datasets_regret", out)
    plt.close(fig)
    write_csv(out / "datasets_regret.csv", rows, ["dataset","stream","method","round","n","mean","lo95","hi95"])


def formatted(row, prefix="", digits=0):
    if row[prefix + "mean"] is None:
        return "—"
    fmt = lambda v: format(v, f",.{digits}f")
    mean = fmt(row[prefix + "mean"])
    if row[prefix + "lo95"] is None:
        return f"{mean} [—]"
    return f"{mean} [{fmt(row[prefix + 'lo95'])}, {fmt(row[prefix + 'hi95'])}]"


def markdown(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def panel_tables(datasets, numbers):
    """Render publication tables in panel order; CSV retains unrounded, flat columns."""
    panels = {k: [] for k in ("endpoints", "paired", "recovery")}
    for ds in datasets:
        for stream in STREAMS:
            part = lambda key: [r for r in numbers[key] if r["dataset"] == ds and r["stream"] == stream]
            title = f"{ds.capitalize()}, {stream}"
            panels["endpoints"].append((title, ["Method", "Seeds", "Final regret [95% CI]", "Last 100k accuracy, % [95% CI]"],
                [[STYLES[r["method"]][0], r["n"], formatted(r, "regret_"), formatted(r, "accuracy_pct_", 2)]
                 for r in part("endpoints")]))
            panels["paired"].append((title, ["Method", "Paired difference [95% CI]", "Method wins", "TC wins", "Ties", "Pairs"],
                [[STYLES[r["method"]][0], formatted(r), r["method_wins"], r["tc_wins"], r["ties"], r["n"]]
                 for r in part("paired")]))
            if stream == "rotation":
                for drift in DRIFTS:
                    cells = [[STYLES[r["method"]][0], formatted(r), r["reached"], r["n"]]
                             for r in part("recovery") if r["drift_round"] == drift]
                    panels["recovery"].append((f"{title} at round {drift:,}",
                        ["Method", "Mean recovery [95% CI]", "Reached", "Seeds"], cells))
    return panels


def write_outputs(out, report_path, datasets, numbers, note=""):
    panels = panel_tables(datasets, numbers)
    out.mkdir(parents=True, exist_ok=True)
    for key, blocks in panels.items():
        rows = numbers[key]
        write_csv(out / f"datasets_{key}.csv", rows, list(rows[0]))
        with (out / f"datasets_{key}.tex").open("w") as f:
            for title, header, cells in blocks:
                n = len(header)
                f.write(r"\begin{tabular}{l" + "r" * (n - 1) + "}\n" + r"\toprule" + "\n")
                f.write(r"\multicolumn{" + str(n) + r"}{l}{\textbf{" + latex_escape(title) + r"}} \\" + "\n")
                f.write(" & ".join(map(latex_escape, header)) + r" \\" + "\n" + r"\midrule" + "\n")
                for row in cells:
                    f.write(" & ".join(map(latex_escape, row)) + r" \\" + "\n")
                f.write(r"\bottomrule" + "\n" + r"\end{tabular}" + "\n\n")
    (out / "datasets_numbers.json").write_text(json.dumps(numbers, indent=2, allow_nan=False) + "\n")
    total = sum(r["n"] for r in numbers["endpoints"])
    expected = len(numbers["endpoints"]) * len(SEEDS)
    lines = [f"# Tracking committee on {datasets[0].capitalize()} and {datasets[1].capitalize()}", "",
             "The preregistered hypothesis requires TC to have lower final regret than each of nine comparators on the same ten seeds, with each paired 95% interval excluding zero. The per-arm weighting rule (F7) is a separately reported TC variant. [Preregistration](../docs/PREREGISTRATION_datasets.md)", ""]
    headline = []
    for r in numbers["hypotheses"]:
        details = []
        if r["failed"]:
            failures = [row for row in numbers["paired"]
                        if (row["dataset"], row["stream"]) == (r["dataset"], r["stream"])
                        and row["tc_hypothesis"] == "fail"]
            better = [STYLES[row["method"]][0] for row in failures if row["hi95"] < 0]
            unresolved = [STYLES[row["method"]][0] for row in failures if row["hi95"] >= 0]
            if better:
                details.append("Lower regret than TC for " + ", ".join(better))
            if unresolved:
                details.append("Paired interval includes zero for " + ", ".join(unresolved))
        if r["incomplete"]:
            details.append("Incomplete for " + ", ".join(STYLES[m][0] for m in r["incomplete"]))
        headline.append([r["dataset"], r["stream"], r["verdict"], f'{r["passed"]}/{r["planned"]}',
                         ". ".join(details) or "All comparisons favored TC"])
    lines.extend([markdown(["Dataset", "Stream", "Hypothesis", "Comparisons passed", "Result"], headline), "",
                  f"The analysis uses {total} of {expected} planned one-million-round trajectories from seeds 10–19. Seed 0 was reserved for stationary crash checks."])
    variants = []
    for row in numbers["paired"]:
        if row["method"] == VARIANT:
            variants.append([row["dataset"], row["stream"], formatted(row), row["method_wins"], row["n"]])
    lines += ["", "### Per-arm weighting variant", "",
              "The paired difference is F7 minus TC in final regret. Negative values favor per-arm weighting.", "",
              markdown(["Dataset", "Stream", "Mean difference [95% CI]", "F7 wins", "Pairs"], variants)]
    if note:
        lines += ["", note]
    provenance = json.loads((ROOT / "logs/followup/openml_sources.json").read_text())
    source_rows = []
    for ds in datasets:
        info = provenance.get(ds)
        if info is not None:
            source_rows.append([ds, info["openml_id"], f'{info["rows"]:,}', info["raw_features"],
                                info["loader_features"], info["arms"]])
    lines += ["", "## Experiment and measures", "",
              markdown(["Dataset", "OpenML ID", "Rows", "Raw features", "Inputs with bias", "Arms"], source_rows), "",
              "Data URLs and SHA-256 checksums cover the OpenML source and local cache. [Dataset provenance](../logs/followup/openml_sources.json)", "",
              "The OpenML loader standardizes each input feature over the whole dataset, appends a constant bias input, and shuffles rows once. Each seed starts at a random position and cycles through that same row order. Each class has one arm. A correct arm earns one reward. In the rotation stream the rewarded arm advances one position modulo the number of classes every 200,000 rounds. All methods retain their Forest Cover Type settings.",
              "", "Regret counts missed rewards relative to a perfect classifier. Final accuracy is the percentage of correct arm selections in the last 100,000 rounds. Tables report two-sided Student t intervals over seeds. Each comparison subtracts TC regret from the comparator’s regret on the same seed, so a positive difference favors TC. A win requires strictly lower regret. The preregistered test uses individual paired intervals.", "",
              "## Regret trajectories", "",
              "Shading shows pointwise 95% intervals. Vertical dotted lines mark label rotations. The vertical scale is shared within each dataset. [Figure (PDF)](../paper_materials/datasets_regret.pdf) · [PNG](../paper_materials/datasets_regret.png) · [Plotted values (CSV)](../paper_materials/datasets_regret.csv)", ""]
    for key, title in (("endpoints","Final regret and accuracy"),("paired","Paired final regret against TC"),
                       ("recovery","Recovery after each label rotation")):
        lines += [f"## {title}", ""]
        if key == "recovery":
            lines += ["For each seed and drift, recovery is the end of the first 5,000-round block whose accuracy reaches 95% of that seed’s mean in the preceding 100,000 rounds. Seeds that miss the threshold contribute the full 200,000 rounds. The reached count distinguishes a final-block recovery from censoring.", ""]
        lines += [f"[Full-precision CSV](../paper_materials/datasets_{key}.csv) · [LaTeX booktabs](../paper_materials/datasets_{key}.tex)", ""]
        for panel, headers, cells in panels[key]:
            lines += ["### " + panel, "", markdown(headers, cells), ""]
    lines += ["Regenerate these tables and curves from stored results with `python scripts/report_datasets.py`.", ""]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "paper_materials")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/REPORT_datasets.md")
    parser.add_argument("--datasets", nargs=2, default=["letter", "pendigits"], choices=["letter","pendigits","satimage"])
    parser.add_argument("--incomplete-reason", help="Allow and explain missing evaluation trajectories at the deadline.")
    args = parser.parse_args()
    if len(set(args.datasets)) != 2:
        parser.error("Two distinct datasets are required.")
    runs = {ds: read_dataset(args.results, ds) for ds in args.datasets}
    numbers = summaries(args.datasets, runs)
    missing = [row for row in numbers["endpoints"] if row["n"] < len(SEEDS)]
    if missing and not args.incomplete_reason:
        parser.error(f'{len(missing)} method/stream cohorts have fewer than ten seeds.')
    write_outputs(args.output, args.report, args.datasets, numbers, args.incomplete_reason if missing else "")
    draw_curves(args.output, args.datasets, runs)


if __name__ == "__main__":
    main()

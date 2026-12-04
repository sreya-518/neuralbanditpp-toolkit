"""Regenerate the report figures and tables from completed experiment archives."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ANALYSIS = RESULTS / "track5/final/analysis"
ABRUPT = RESULTS / "track5/final/abrupt_drift"
BASES = ("nb1", "nb2", "nb3", "linucb")
ENVIRONMENTS = (("stationary", "Stationary"), ("abrupt_drift", "Abrupt drift"))
PAPER_STATIONARY_TAIL = {"nb2": 76, "nb3": 73, "linucb": 72}
STYLE = {
    "linucb": ("LinUCB", "#2a3038", ":"),
    "nb1": ("NB1", "#776324", "-."),
    "nb2": ("NB2", "#136b9e", "-"),
    "nb3": ("NB3", "#79548a", "--"),
    "nb2_window_replay": ("NB2 + window", "#a5461b", "--"),
    "nb2_oracle_reset": ("NB2 + known-time reset", "#187965", "-."),
    "nb3_window_replay": ("NB3 + window", "#a5461b", "-"),
}
INK = "#192c3b"
SOFT_INK = "#3f5361"
GRID = "#dbe3e9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": SOFT_INK, "ytick.color": SOFT_INK,
    "axes.edgecolor": "#adbac4", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "legend.fontsize": 8.2, "pdf.fonttype": 42, "axes.axisbelow": True,
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def save_figure(fig, output, name, axes=(), legends=()):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for legend in legends:
        bounds = legend.get_window_extent(renderer)
        if any(bounds.overlaps(axis.get_window_extent(renderer)) for axis in axes):
            raise ValueError(f"Legend overlaps the data area in {name}")
        if not all(fig.bbox.contains(x, y) for x, y in bounds.get_points()):
            raise ValueError(f"Legend extends beyond the canvas in {name}")
    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 240})):
        fig.savefig(output / f"{name}.{extension}", facecolor="white", **kwargs)
    plt.close(fig)


def panels(*, shared_legend, height=3.1):
    fig = plt.figure(figsize=(7.25, height), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.17))
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharey=left)
    right.tick_params(axis="y", labelleft=False)
    legend_axes = (fig.add_subplot(grid[1, :]),) if shared_legend else (
        fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]),
    )
    for axis in legend_axes:
        axis.set_axis_off()
    return fig, (left, right), legend_axes


def add_line(axis, key, x, y):
    label, color, style = STYLE[key]
    axis.plot(x, y, color=color, linestyle=style, linewidth=1.7, label=label)


def add_legend(axis, source, columns):
    handles, labels = source.get_legend_handles_labels()
    return axis.legend(handles, labels, loc="center", ncol=columns, frameon=False,
                       handlelength=2.7, columnspacing=1.15, borderaxespad=0)


def baseline_plots(output):
    observed = []
    reference = []
    for use_reference in (False, True):
        fig, axes, (legend_axis,) = panels(shared_legend=True)
        for axis, (environment, title) in zip(axes, ENVIRONMENTS):
            for algorithm in BASES:
                raw = read_csv(RESULTS / environment / f"{algorithm}_seed_0.csv")
                blocks = [row for row in raw if int(row["round"]) % 10_000 == 0]
                ends = np.array([int(row["round"]) for row in blocks])
                rewards = np.array([int(row["cumulative_reward"]) for row in blocks])
                if not np.array_equal(ends, np.arange(10_000, 1_000_001, 10_000)):
                    raise ValueError(f"Missing 10,000-round endpoints for {environment}/{algorithm}")
                if use_reference:
                    time = np.r_[0, ends]
                    reward = np.r_[0, rewards]
                    expected = 93 * (time // 100)
                    gap = expected - reward
                    add_line(axis, algorithm, time / 1000, gap / 1000)
                    reference.extend(zip([environment] * len(time), [algorithm] * len(time),
                                         time, reward, expected, gap))
                else:
                    correct = np.diff(rewards, prepend=0)
                    midpoint = ends - 5000
                    add_line(axis, algorithm, midpoint / 1000, correct / 100)
                    observed.extend(zip([environment] * len(ends), [algorithm] * len(ends),
                                        ends - 9_999, ends, midpoint, correct, correct / 100))
            if environment == "abrupt_drift":
                axis.axvline(500, color="#718390", linewidth=0.85)
            axis.set(title=title, xlabel="Interaction round (thousands)", xlim=(0, 1000))
            axis.set_xticks(np.arange(0, 1001, 200))
            axis.grid(axis="y", color=GRID, linewidth=0.65)
        if use_reference:
            axes[0].set(ylabel="Cumulative gap to fixed 93% reference\n(thousands of rewards)", ylim=(0, 630))
            name = "figure-s1-regret-93pct-reference"
        else:
            axes[0].set(ylabel="10,000-round accuracy (%)", ylim=(0, 80))
            name = "figure-1-baseline-curves"
        save_figure(fig, output, name, axes, (add_legend(legend_axis, axes[0], 4),))
    write_csv(output / "figure-1-baseline-curves.csv",
              ("environment", "algorithm", "first_round", "last_round", "plot_midpoint",
               "correct", "accuracy_pct"), observed)
    write_csv(output / "figure-s1-regret-93pct-reference.csv",
              ("environment", "algorithm", "round", "observed_cumulative_reward",
               "expected_reward_at_fixed_93pct", "gap_to_fixed_93pct"), reference)


def drift_plot(output):
    archived = read_csv(ANALYSIS / "aligned_reward.csv")
    fig, axes, legend_axes = panels(shared_legend=False, height=3.26)
    panels_data = (
        ("NB2 and known-time reset", ("nb2", "nb2_window_replay", "nb2_oracle_reset", "linucb")),
        ("NB3 transfer", ("nb3", "nb3_window_replay", "linucb")),
    )
    selected = []
    legends = []
    for axis, legend_axis, (title, algorithms) in zip(axes, legend_axes, panels_data):
        axis.axvspan(0, 5, color="#e8eff4", zorder=0)
        axis.axvline(0, color="#718390", linewidth=0.85)
        for algorithm in algorithms:
            series = sorted(
                (int(row["offset"]), float(row["mean"])) for row in archived
                if row["algorithm"] == algorithm and -10000 <= int(row["offset"]) < 10000
            )
            if [start for start, _ in series] != list(range(-10000, 10000, 500)):
                raise ValueError(f"Missing aligned reward blocks for {algorithm}")
            offsets, rewards = np.array(series).T
            add_line(axis, algorithm, (offsets + 250) / 1000, 100 * rewards)
            selected.extend((title, algorithm, start, start + 499, mean * 100) for start, mean in series)
        axis.set(title=title, xlabel="Rounds from drift (thousands)", xlim=(-10, 10), ylim=(0, 82))
        axis.set_xticks(np.arange(-10, 11, 5))
        axis.grid(axis="y", color=GRID, linewidth=0.65)
        legends.append(add_legend(legend_axis, axis, 2))
    axes[0].set_ylabel("500-round accuracy (%)")
    save_figure(fig, output, "figure-2-drift-curves", axes, legends)
    write_csv(output / "figure-2-drift-curves.csv",
              ("panel", "algorithm", "first_relative_round", "last_relative_round", "accuracy_pct"), selected)


def replay_plot(output, per_drift):
    methods = (
        ("nb2_full_replay", "Full history"), ("nb2_window_replay", "Uniform window"),
        ("nb2_decay_replay", "Age decay"), ("nb2_lstm_replay", "LSTM window"),
    )
    fig, axes, (legend_axis,) = panels(shared_legend=True, height=2.75)
    left, right = axes
    old = [100 * float(per_drift[key]["post_pre_drift_replay_fraction"]) for key, _ in methods]
    errors = [int(per_drift[key]["post_window_oracle_regret"]) for key, _ in methods]
    baseline = int(per_drift["nb2"]["post_window_oracle_regret"])
    y = np.arange(len(methods))
    left.barh(y, old, color="#136b9e", height=0.58)
    left.set_yticks(y, [label for _, label in methods])
    left.set(xlabel="Pre-drift records among replay draws (%)", xlim=(0, 115), ylim=(3.55, -0.55))
    for position, value in zip(y, old):
        left.text(value + 2.2, position, f"{value:.1f}%", va="center", fontsize=8.3)
    right.scatter(errors, y, color="#a5461b", s=34, zorder=3)
    right.axvline(baseline, color="#136b9e", linestyle=":", linewidth=1.25,
                  label=f"NB2 without replay ({baseline:,} errors)")
    right.set(xlabel="Errors in first 5,000 post-drift rounds", xlim=(3430, 4370))
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for position, value in zip(y, errors):
        right.text(value + 22, position, f"{value:,}", va="center", fontsize=8.3)
    for axis in axes:
        axis.grid(axis="x", color=GRID, linewidth=0.65)
        axis.tick_params(axis="y", length=0)
    save_figure(fig, output, "figure-3-replay-composition", axes,
                (add_legend(legend_axis, right, 1),))
    write_csv(output / "figure-3-replay-composition.csv",
              ("algorithm", "label", "pre_drift_replay_pct", "post_5000_errors", "nb2_reference_errors"),
              ((key, label, fraction, error, baseline)
               for (key, label), fraction, error in zip(methods, old, errors)))


def save_table(output, name, title, note, headers, rows, widths, *, left=1, width=7.25,
               highlights=()):
    """Export one editable CSV and one typeset table in vector and raster formats."""
    fig = plt.figure(figsize=(width, 1.2 + len(rows) * 0.25), facecolor="white")
    fig.text(0.025, 0.94, title, va="top", color=INK, fontsize=13.5, fontweight="bold")
    fig.text(0.025, 0.84, note, va="top", color=SOFT_INK, fontsize=8.2, linespacing=1.35)
    axis = fig.add_axes([0.025, 0.055, 0.95, 0.64])
    axis.set_axis_off()
    normalized = [value / sum(widths) for value in widths]
    table = axis.table(cellText=rows, colLabels=headers, colWidths=normalized,
                       cellLoc="right", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.75)
        cell.PAD = 0.055
        text = cell.get_text()
        if row == 0:
            cell.set_facecolor("#25465a")
            text.set_color("white")
            text.set_weight("bold")
        else:
            cell.set_facecolor("#edf3f7" if row % 2 else "#f7f9fb")
            if (row - 1, col) in highlights:
                text.set_weight("bold")
                text.set_color("#115378")
        text.set_ha("left" if col < left else "right")
    save_figure(fig, output, name)
    write_csv(output / f"{name}.csv", [header.replace("\n", " ") for header in headers], rows)


def pct(value):
    return f"{100 * float(value):.2f}"


def signed(value):
    return f"{value:+,}" if value else "0"


def reproduction_table(output, runs):
    rows = []
    for key in BASES:
        stat, drift = runs["stationary", key], runs["abrupt_drift", key]
        published = PAPER_STATIONARY_TAIL.get(key)
        rows.append((
            STYLE[key][0], pct(stat["cumulative_accuracy"]), pct(stat["tail_accuracy"]),
            pct(drift["cumulative_accuracy"]), pct(drift["tail_accuracy"]),
            "–" if published is None else published,
            "–" if published is None else f"{100 * float(stat['tail_accuracy']) - published:+.2f}",
        ))
    save_table(
        output, "table-1-reproduction", "Baseline reproduction",
        "Accuracy (%). Tail = last 100,000 rounds. Source tails are from Allesiardo et al. (2014), §5, stationarity.\n"
        "Tail gap = project stationary tail minus source stationary tail (percentage points).",
        ("Method", "Stationary\nfull", "Stationary\ntail", "Abrupt drift\nfull", "Abrupt drift\ntail",
         "Source\nstat. tail", "Tail gap\n(pp)"),
        rows, (1.1, 1, 1, 1.08, 1.08, 0.95, 0.8),
        highlights=((3, 1), (3, 2), (1, 3), (3, 4)),
    )


def ablation_table(output, runs):
    effects = (
        ("", "None"), ("_full_replay", "Full history"), ("_window_replay", "Uniform window"),
        ("_decay_replay", "Age decay"), ("_lstm_replay", "LSTM replay"),
        ("_lstm_reset", "LSTM reset"), ("_lstm_replay_reset", "LSTM replay + reset"),
        ("_oracle_reset", "Known-time reset"),
    )
    rows = []
    for family in ("nb2", "nb3"):
        reference = int(float(runs["abrupt_drift", family]["post_window_oracle_regret"]))
        for suffix, label in effects:
            key = family + suffix
            drift = runs.get(("abrupt_drift", key))
            if drift is None:
                continue
            stationary = runs.get(("stationary", key))
            stat = ("–", "–") if stationary is None else (
                pct(stationary["cumulative_accuracy"]), pct(stationary["tail_accuracy"]),
            )
            reg = int(float(drift["post_window_oracle_regret"]))
            recovery = drift["recovery_rounds_when_confirmed"]
            rows.append((
                family.upper(), label, *stat, pct(drift["cumulative_accuracy"]), pct(drift["tail_accuracy"]),
                f"{reg:,}", signed(reg - reference), f"{float(recovery) / 1000:.1f}" if recovery else "–",
            ))
    save_table(
        output, "table-2-ablation", "Formal replay and reset ablations",
        "Full and tail are accuracies (%). Post errors counts mistakes in the first 5,000 post-drift rounds.\n"
        "Δ errors is the change versus the same unmodified NB policy. Recovery is in thousands of rounds.",
        ("Base", "Intervention", "Stat.\nfull", "Stat.\ntail", "Drift\nfull", "Drift\ntail",
         "Post\nerrors", "Δ errors", "Recovery"),
        rows, (0.65, 2, 0.72, 0.72, 0.72, 0.72, 0.92, 0.85, 1), left=2,
        highlights=((2, 4), (3, 2), (3, 3), (4, 4), (6, 4), (7, 6)),
    )


def phase_counts(path):
    endpoints = {int(row["round"]): int(row["cumulative_reward"]) for row in read_csv(path)}
    return np.diff([0, *(endpoints[round_] for round_ in (500_000, 505_000, 1_000_000))])


def phase_table(output):
    treatments = (
        ("nb2", "full_replay", "NB2 full history"),
        ("nb2", "window_replay", "NB2 uniform window"),
        ("nb2", "decay_replay", "NB2 age decay"),
        ("nb2", "oracle_reset", "NB2 known-time reset"),
        ("nb3", "window_replay", "NB3 uniform window"),
    )
    base = {family: phase_counts(RESULTS / "abrupt_drift" / f"{family}_seed_0.csv")
            for family in ("nb2", "nb3")}
    rows = []
    for family, suffix, label in treatments:
        algorithm = f"{family}_{suffix}"
        delta = phase_counts(ABRUPT / f"{algorithm}_s0" / f"{algorithm}_seed_0.csv") - base[family]
        rows.append((label, *(signed(int(value)) for value in delta), signed(int(delta.sum()))))
    save_table(
        output, "table-3-phase-deltas", "Where correct decisions were gained or lost",
        "Changes are relative to the unmodified policy over 500,000 pre-drift rounds,\n"
        "the first 5,000 post-drift rounds, and the remaining 495,000 rounds.",
        ("Intervention", "Before drift", "First 5,000", "Later", "Total"),
        rows, (2.8, 1.2, 1.2, 1.08, 1.11),
    )


def reproducibility_table(output):
    rows = (
        ("Prepare", "scripts/prepare_data.py"),
        ("Reproduce", "scripts/run_experiment.py"),
        ("Calibrate", "scripts/train_drift_detector.py"),
        ("Extend", "scripts/run_track5.py"),
        ("Analyze", "scripts/analyze_track5.py"),
        ("Formal metrics", "results/track5/final/analysis/"),
        ("Pilot", "results/track5/pilot_analysis/"),
        ("Article figures", "scripts/build_report_figures.py"),
    )
    save_table(
        output, "table-4-reproducibility", "Project entry points and evidence",
        "Commands and file checks are in output/pdf/REPRODUCE.md.",
        ("Stage", "Project entry point or output"), rows, (1.7, 4), left=2, width=6.2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/report_figures_revision")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    per_drift = {row["algorithm"]: row for row in read_csv(ANALYSIS / "per_drift.csv")}
    runs = {(row["environment"], row["algorithm"]): row for row in read_csv(ANALYSIS / "per_seed.csv")}
    baseline_plots(output)
    drift_plot(output)
    replay_plot(output, per_drift)
    reproduction_table(output, runs)
    ablation_table(output, runs)
    phase_table(output)
    reproducibility_table(output)
    print(f"Generated eight figures and tables in {output}")


if __name__ == "__main__":
    main()

"""Tables from results/ -> paper/tables/<name>.tex (tabular for the paper) and <name>.md (for the README)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from nb import algos, metrics  # noqa: E402
from nb.run import RESULTS, profile_jobs, read_config, slug, tuning_jobs, tuning_selection, view  # noqa: E402

TABLES = ROOT / "paper" / "tables"
RESULT_METHODS = ["Random", "Banditron", "LinUCB", "CTS", "NB2", "NB3-raw", "NB3-clip", "NB3-clip+C1"]
PAPER_ACCURACY = {"Banditron": 57, "LinUCB": 72, "CTS": 73, "NB2": 76, "NB3-raw": 73}  # the original's Sec. 5, in %
LAMBDAS = ["0.01", "0.1", "1"]
REGRET_SPAN = 250_000
SCIENTIFIC = re.compile(r"(\d(?:\.\d+)?)e([-+]\d+)")
SYMBOL = {"gamma": ("$\\gamma$", "γ"), "alpha": ("$\\alpha$", "α"), "v": ("$v$", "v"), "eta": ("$\\eta$", "η"),
          "c": ("$c$", "c"), "gamma_model": ("$\\gamma_{\\mathrm{model}}$", "γ_model")}


def text(cell, fmt):
    """A cell is one string valid in both formats, or a (tex, markdown) pair; "--" is an en dash. In LaTeX, a cell
    that is only a number in e-notation, such as a p-value, is set as m × 10^e."""
    s = cell[fmt == "md"] if isinstance(cell, tuple) else cell
    if fmt == "md":
        return s.replace("--", "–")
    m = SCIENTIFIC.fullmatch(s)
    return f"${m[1]} \\times 10^{{{int(m[2])}}}$" if m else s


def stack(*lines, align="c", pos="b"):
    """A cell on several lines in LaTeX and on one line in Markdown; each line is a string or a (tex, md) pair."""
    return (f"\\begin{{tabular}}[{pos}]{{@{{}}{align}@{{}}}}" + " \\\\ ".join(text(s, "tex") for s in lines)
            + "\\end{tabular}", " ".join(text(s, "md") for s in lines))


def bold(cell):
    return (f"\\textbf{{{text(cell, 'tex')}}}", f"**{text(cell, 'md')}**")


def write(name, header, rows, spec=None):
    """`spec` is the LaTeX column specification; the default is one l column, then r columns."""
    TABLES.mkdir(parents=True, exist_ok=True)
    tex = ["\\begin{tabular}{" + (spec or "l" + "r" * (len(header) - 1)) + "}", "\\toprule",
           " & ".join(text(h, "tex") for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(text(c, "tex") for c in row) + " \\\\" for row in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    md = ["| " + " | ".join(text(h, "md") for h in header) + " |", "|---" * len(header) + "|"]
    md += ["| " + " | ".join(text(c, "md") for c in row) + " |" for row in rows]
    (TABLES / f"{name}.tex").write_text("\n".join(tex) + "\n")
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"wrote paper/tables/{name}.tex and .md")


def pct(x):
    return f"{100 * x:.1f}"


def thousands(x):
    return f"{x:,.0f}"


def pct_header(label):
    return (f"{label} (\\%)", f"{label} (%)")


def rounds(r):
    return "not recovered" if np.isinf(r) else f"{r / 1000:.0f}k"


def tuning_tables(base):
    """One row per configuration with its metrics averaged over the stage's seeds; the selection in bold.

    The prefix stage gives one table for all baselines, the drift stage one table per algorithm.
    """
    jobs = tuning_jobs(base)
    params_of = {job["label"]: job["params"] for job in jobs}
    selection = tuning_selection(base)
    for algo in sorted({job["algo"] for job in jobs} - set(selection)):
        print(f"skipped the tuning table of {algo}: its tuning runs are not all finished")
    prefix = []
    for algo, (chosen, summary) in selection.items():
        drift = []
        for label, s in summary.items():
            params = {k: v for k, v in params_of[label].items() if k != "stage"}
            m = s["mean"]
            mark = bold if params == chosen else (lambda c: c)
            if params_of[label]["stage"] == "prefix":
                (key, value), = params.items()
                prefix.append([mark(algo), SYMBOL[key], mark(f"{value:g}"), mark(f"{m['regret']:,.0f}")])
            else:
                drift.append([mark(f"{v:g}") for v in params.values()]
                             + [mark(pct(m["pre_drift_accuracy"])), mark(f"{m['post_drift_regret']:,.0f}"),
                                mark(rounds(m["drift_recovery"]))])
        if drift:
            write(f"tuning_{slug(algo)}", [SYMBOL[k] for k in chosen] + [
                pct_header("Accuracy, 400k--500k"), "Oracle regret, 500k--750k", "Drift recovery"], drift)
    if prefix:
        write("tuning_baselines", ["Algorithm", "Parameter", "Value", "Oracle regret, rounds 0--100k"], prefix)


def summary(profile, base):
    """Accuracy and compute per algorithm and setting, mean ± std over seeds; "--" unless every seed has run."""
    cfg, runs = view(profile)
    T = cfg["T"]
    tail = 100_000 if T >= 200_000 else T
    span = "last 100k" if tail < T else f"all {T // 1000}k"
    header = ["Algorithm"]
    for setting in cfg["settings"]:
        header.append(pct_header(f"Accuracy, {setting}, {span}"))
    header.append("Seconds per 100k rounds")
    rows = []
    for name in algos.expand(cfg["algos"], base):
        row = [name]
        seconds = []
        for setting in cfg["settings"]:
            by_seed = runs.get((name, setting), {})
            if not all(seed in by_seed for seed in cfg["seeds"]):
                row.append("--")
                continue
            done = [by_seed[seed] for seed in cfg["seeds"]]
            seconds += [a["seconds"].sum() / (T / 100_000) for a in done]
            row.append(mean_std([a["correct"][-(tail // 1000):].sum() / tail for a in done], pct))
        row.append(f"{np.mean(seconds):.1f}" if seconds else "--")
        rows.append(row)
    if any(cell != "--" for row in rows for cell in row[1:-1]):
        write(f"summary_{profile}", header, rows)


def mean_std(values, fmt):
    if len(values) == 1:
        return fmt(values[0])
    return (f"{fmt(np.mean(values))} $\\pm$ {fmt(np.std(values, ddof=1))}",
            f"{fmt(np.mean(values))} ± {fmt(np.std(values, ddof=1))}")


def finished(profile, names):
    """(config, runs) of `profile` if every method in `names` has run on every seed and setting, else None."""
    cfg, runs = view(profile)
    done = all(seed in runs.get((name, setting), {}) for name in names for setting in cfg["settings"]
               for seed in cfg["seeds"])
    return (cfg, runs) if done else None


def results(profile, base, names=RESULT_METHODS):
    """The main comparison: accuracy, oracle regret, recovery at the first drift (DEVIATIONS entry 37), compute."""
    loaded = finished(profile, names)
    if loaded is None:
        return
    cfg, runs = loaded
    T, drift = cfg["T"], cfg["settings"]["drift"]
    rows = []
    for name in names:
        st, dr = ([runs[name, setting][seed]["correct"] for seed in cfg["seeds"]] for setting in ("stationary", "drift"))
        outcomes = [metrics.recovery_outcome(c, drift, base["learning_speed_threshold"])[0] for c in dr]
        seconds = [runs[name, setting][seed]["seconds"].sum() / (T / 100_000)
                   for setting in ("stationary", "drift") for seed in cfg["seeds"]]
        rows.append([name, mean_std([metrics.last_accuracy(c) for c in st], pct),
                     mean_std([metrics.last_accuracy(c) for c in dr], pct),
                     mean_std([metrics.window_regret(c, 0, T) for c in st], thousands),
                     mean_std([metrics.window_regret(c, 0, T) for c in dr], thousands),
                     mean_std([metrics.window_regret(c, drift, drift + REGRET_SPAN) for c in dr], thousands),
                     " / ".join(str(outcomes.count(k)) for k in ("recovered", "not recovered", "not learned")),
                     f"{np.mean(seconds):.1f}"])
    write(f"results_{profile}",
          ["Method", stack("Accuracy,", "stationary,", pct_header("last 100k")),
           stack("Accuracy,", "drift,", pct_header("last 100k")), stack("Total oracle", "regret,", "stationary"),
           stack("Total oracle", "regret, drift"),
           stack("Oracle regret,", f"{drift // 1000}k--{(drift + REGRET_SPAN) // 1000}k"),
           stack(f"Recovery at {drift // 1000}k:", "recovered /", "not recovered /", "not learned"),
           stack("Seconds per", "100k rounds")], rows)


def reproduction(profile):
    """Our stationary last-100k accuracy against the accuracy the original paper reports in Sec. 5 for the same
    method."""
    loaded = finished(profile, list(PAPER_ACCURACY))
    if loaded is None:
        return
    cfg, runs = loaded
    rows = []
    for name, original in PAPER_ACCURACY.items():
        acc = [metrics.last_accuracy(runs[name, "stationary"][seed]["correct"]) for seed in cfg["seeds"]]
        gap = f"{100 * np.mean(acc) - original:+.1f}"
        rows.append([name, str(original), mean_std(acc, pct), (f"${gap}$", gap),
                     str(sum(metrics.collapsed(runs[name, "stationary"][seed]["correct"]) for seed in cfg["seeds"]))])
    write(f"reproduction_{profile}",
          ["Method", stack("Original,", pct_header("Sec. 5")), stack("Ours, last", pct_header("100k")),
           stack(("Ours $-$", "Ours −"), "original (pp)"), stack("Collapsed", f"runs of {len(cfg['seeds'])}")], rows)


def saturation(profile, base, names=("NB2", "NB3-raw", "NB3-clip", "NB3-clip+C1")):
    """Fraction of saturated networks (DEVIATIONS entry 28) per learning step, averaged over rounds and seeds;
    NB1 pools its five configurations with each learning step."""
    nb1 = algos.expand(["NB1"], base)
    loaded = finished(profile, list(names) + nb1)
    if loaded is None:
        return
    cfg, runs = loaded

    def cell(labels, lr):
        return " / ".join(pct(np.mean([runs[label, setting][seed][f"saturation_lr{lr}"].mean()
                                       for label in labels for seed in cfg["seeds"]]))
                          for setting in ("stationary", "drift"))

    rows = [["NB1"] + [cell([n for n in nb1 if n.endswith(f"-lr{lr}")], lr) for lr in LAMBDAS]]
    rows += [[name] + [cell([name], lr) for lr in LAMBDAS] for name in names]
    write(f"saturation_{profile}", ["Method"] + [stack((f"$\\lambda = {lr}$,", f"λ = {lr},"), "stationary /",
                                                       pct_header("drift")) for lr in LAMBDAS], rows)


def readme_summary():
    """Three methods × three metrics for the README template table, mean ± std over evaluation seeds 0–4."""
    names = [("NB3-raw", "NB3-raw (NeuralBandit, paper-faithful)"),
             ("NB3-clip", "NB3-clip (NeuralBandit, stabilized)"),
             ("NB3-clip+C1", "NB3-clip+C1 (my Neural Bandit++)")]
    loaded = finished("main", [name for name, _ in names])
    if loaded is None:
        return
    cfg, runs = loaded
    drift = cfg["settings"]["drift"]
    metrics_cols = [
        (f"Oracle regret, {drift // 1000}k–{(drift + REGRET_SPAN) // 1000}k",
         lambda name: [metrics.window_regret(runs[name, "drift"][s]["correct"], drift, drift + REGRET_SPAN)
                       for s in cfg["seeds"]], thousands),
        (f"Excess drift regret, {drift // 1000}k–{(drift + REGRET_SPAN) // 1000}k",
         lambda name: [metrics.excess_regret(runs[name, "drift"][s]["correct"],
                                             runs[name, "stationary"][s]["correct"],
                                             drift, drift + REGRET_SPAN) for s in cfg["seeds"]], thousands),
        ("Accuracy, stationary, last 100k (%)",
         lambda name: [metrics.last_accuracy(runs[name, "stationary"][s]["correct"]) for s in cfg["seeds"]], pct),
    ]
    rows = [[label, metric, mean_std(values(name), fmt)]
            for name, label in names for metric, values, fmt in metrics_cols]
    write("readme_summary", ["Method", "Metric", "Mean ± std over seeds"], rows)


def runtimes(base):

    """Runs and compute time per results/ folder, then in total for `--profile main` from scratch: its tuning grids
    and every run of the profiles it includes. Compute time sums the bandit loop's wall-clock seconds over the
    runs; dividing by the number of worker processes gives a lower bound on the elapsed time. Skipped unless every
    run of `--profile main` is finished, so that a partial results/ cannot overwrite the table."""
    main = read_config("main")
    workers = main["workers"]
    jobs = (tuning_jobs(base) if main["run_tuning"] else []) + profile_jobs("main", base)
    total = sorted({Path(job["out"]) for job in jobs})
    if not all(f.exists() for f in total):
        print("skipped the runtimes table: not every run of --profile main is finished")
        return

    def row(label, files):
        minutes = sum(np.load(f)["seconds"].sum() for f in files) / 60
        return [label, str(len(files)), f"{minutes:,.0f}", f"{minutes / workers:,.1f}"]

    rows = [row(folder.name, files) for folder in sorted(p for p in RESULTS.iterdir() if p.is_dir())
            if (files := sorted(folder.glob("*.npz")))]
    rows.append(row(("Total for the \\texttt{main} profile", "Total for the `main` profile"), total))
    write("runtimes", ["Results folder", "Runs", "Compute (minutes)", f"Compute / {workers} workers (minutes)"], rows)


if __name__ == "__main__":
    base = read_config("base")
    tuning_tables(base)
    for profile in ("smoke", "dev", "ablation", "scenarios", "main", "main10", "full"):
        summary(profile, base)
    for profile in ("main", "main10"):
        results(profile, base)
    reproduction("main")
    saturation("main", base)
    readme_summary()
    runtimes(base)

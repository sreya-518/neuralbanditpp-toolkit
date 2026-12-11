"""Reproduce the main result in one command: the tracking committee (TC) against the
original NeuralBandit committees and the baselines on Covertype.

    python reproduce.py                 # full run: 2.5M rounds, seeds 10-19, both streams
    python reproduce.py --quick         # smoke test: seeds 10-11, a tenth of the horizon
    python reproduce.py --workers 4     # parallel runs (default: CPU cores - 1, at most 11)

C0 is the stationary stream; in C1 the class labels rotate every 500k rounds. Regret is
0.93 x rounds - cumulative reward, as in the original paper. Each run uses exactly the
configuration and seeds of the experiment it comes from (repro_final, stage1_core,
stage1_f7_f9, stage1_g). The paper's runs used Linux, Python 3.11 and
requirements-lock.txt. On another platform the linear baselines and Banditron still match
exactly, but floating-point differences in the networks can change the neural runs
slightly (well within seed-to-seed variation).

Finished runs are stored under results/checkpoints/ and reused if the command is run
again. The table is written to results/main_table.csv and results/main_table.md, and
mean cumulative regret curves to results/main_regret.png.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

# One thread per run; parallelism comes from running several runs at once.
for _var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from ncb import experiments as E  # noqa: E402
from ncb.checkpoints import run_checkpointed  # noqa: E402
from ncb.data import load_dataset  # noqa: E402
from ncb.runner import RESULTS_DIR  # noqa: E402
from run_experiment import lower_priority, parse_seeds, scale_spec  # noqa: E402

EVAL_SEEDS = tuple(range(10, 20))
REFERENCE_ACCURACY = 0.93
LAST_WINDOW = 100_000

# (row name, experiment it comes from, run label within that experiment)
METHODS = [
    ("TC (ours)", "stage1_core", "TC"),
    ("TC, per-arm weights (post hoc)", "stage1_f7_f9", "F7 per arm"),
    ("NB2 as printed (drawn model)", "repro_final", "NB2-printed (drawn model)"),
    ("NB3 as printed", "repro_final", "NB3-printed"),
    ("NB2 (T1), figure-matching", "repro_final", "NB2 (T1)"),
    ("NB3, committee-wide probability", "repro_final", "NB3 (committee-wide)"),
    ("NeuralUCB", "stage1_g", "NeuralUCB"),
    ("Neural Thompson sampling", "stage1_g", "NeuralTS"),
    ("LinUCB", "repro_final", "LinUCB"),
    ("LinTS", "repro_final", "LinTS"),
    ("Banditron", "repro_final", "Banditron"),
]
STREAMS = ("C0", "C1")

# Final regret reported in the paper (means over seeds 10-19), for comparison.
REPORTED = {
    "TC": (309478.6, 430965.6),
    "F7 per arm": (302315.7, 420905.0),
    "NB2-printed (drawn model)": (362021.4, 560275.7),
    "NB3-printed": (371087.3, 526723.7),
    "NB2 (T1)": (450841.6, 685977.1),
    "NB3 (committee-wide)": (561303.5, 697086.0),
    "NeuralUCB": (328803.1, 785925.9),
    "NeuralTS": (330681.3, 687187.0),
    "LinUCB": (527850.2, 1267832.0),
    "LinTS": (527634.6, 1299053.2),
    "Banditron": (891213.3, 1001803.3),
}


def build_specs(seeds, factor):
    specs = []
    for experiment in dict.fromkeys(exp for _, exp, _ in METHODS):
        wanted = {label for _, exp, label in METHODS if exp == experiment}
        dataset, runs = E.EXPERIMENTS[experiment](seeds=seeds)
        assert dataset == "covtype", (experiment, dataset)
        for spec in runs:
            stream, label = spec.label.split("/", 1)
            if stream in STREAMS and label in wanted:
                specs.append(spec)
    if factor != 1.0:
        for spec in specs:
            scale_spec(spec, factor)
    expected = len(METHODS) * len(STREAMS) * len(seeds)
    if len(specs) != expected:
        raise RuntimeError(f"expected {expected} runs, found {len(specs)}")
    return specs


def summarise(specs, results):
    """Final regret and last-100k accuracy per method and stream, over seeds."""
    by_label = {}
    for spec, res in zip(specs, results):
        cum = np.asarray(res["cum_reward"], dtype=np.float64)
        regret = REFERENCE_ACCURACY * spec.horizon - cum[-1]
        window = min(LAST_WINDOW, spec.horizon)
        steps = window // spec.log_every
        before = cum[-1 - steps] if steps < len(cum) else 0.0
        accuracy = 100.0 * (cum[-1] - before) / window
        curve = REFERENCE_ACCURACY * spec.log_every * np.arange(1, len(cum) + 1) - cum
        by_label.setdefault(spec.label, []).append((spec.seed, regret, accuracy, curve, spec.log_every))
    rows = []
    for name, _, label in METHODS:
        for i, stream in enumerate(STREAMS):
            items = sorted(by_label[f"{stream}/{label}"])
            regrets = np.array([r for _, r, _, _, _ in items])
            accs = np.array([a for _, _, a, _, _ in items])
            ddof = 1 if len(items) > 1 else 0
            rows.append(dict(
                method=name, label=label, stream=stream, n=len(items),
                seeds=",".join(str(s) for s, *_ in items),
                regret_mean=regrets.mean(), regret_std=regrets.std(ddof=ddof),
                accuracy_mean=accs.mean(), accuracy_std=accs.std(ddof=ddof),
                reported_regret_mean=REPORTED[label][i],
                curve=np.mean([c for *_, c, _ in items], axis=0), log_every=items[0][4],
            ))
    return rows


def write_outputs(rows, suffix, full, drift_period):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["method", "stream", "n", "seeds", "regret_mean", "regret_std",
              "accuracy_mean", "accuracy_std", "reported_regret_mean"]
    with (RESULTS_DIR / f"main_table{suffix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def cell(row, key, scale=1.0, digits=1):
        return f"{row[key + '_mean'] / scale:.{digits}f} ± {row[key + '_std'] / scale:.{digits}f}"

    lines = ["| Method | C0 final regret (k) | C1 final regret (k) | C0 last-100k acc. (%) | C1 last-100k acc. (%)"
             + (" | Reported C0 / C1 (k) |" if full else " |"),
             "|---|---:|---:|---:|---:|" + ("---:|" if full else "")]
    for name, _, label in METHODS:
        c0, c1 = (next(r for r in rows if r["label"] == label and r["stream"] == s) for s in STREAMS)
        line = (f"| {name} | {cell(c0, 'regret', 1000)} | {cell(c1, 'regret', 1000)} "
                f"| {cell(c0, 'accuracy')} | {cell(c1, 'accuracy')} |")
        if full:
            line += f" {c0['reported_regret_mean'] / 1000:.1f} / {c1['reported_regret_mean'] / 1000:.1f} |"
        lines.append(line)
    n = rows[0]["n"]
    lines.append("")
    lines.append(f"Mean ± standard deviation over {n} seed(s) ({rows[0]['seeds']}).")
    if not full:
        lines.append("Shortened run: these numbers are not comparable with the paper's.")
    table = "\n".join(lines) + "\n"
    (RESULTS_DIR / f"main_table{suffix}.md").write_text(table, encoding="utf-8")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, stream, title in zip(axes, STREAMS, ("C0: stationary", f"C1: labels rotate every {drift_period:,} rounds")):
        for name, _, label in METHODS:
            row = next(r for r in rows if r["label"] == label and r["stream"] == stream)
            x = row["log_every"] * np.arange(1, len(row["curve"]) + 1)
            bold = label == "TC"
            ax.plot(x, row["curve"] / 1000, label=name, lw=2.4 if bold else 1.1,
                    color="black" if bold else None, zorder=3 if bold else 2)
        ax.set_title(title)
        ax.set_xlabel("round")
        ax.set_ylabel("cumulative regret (thousands)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"main_regret{suffix}.png", dpi=150)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="seeds 10-11 and a tenth of the horizon (smoke test)")
    ap.add_argument("--seeds", type=parse_seeds, default=None, help='e.g. "10-19" (default) or "10,11"')
    ap.add_argument("--workers", type=int, default=max(1, min(11, (os.cpu_count() or 2) - 1)),
                    help="runs in parallel (default: CPU cores - 1, at most 11)")
    ap.add_argument("--priority", choices=("low", "normal"), default="low",
                    help="'low' keeps an interactive machine responsive (default)")
    args = ap.parse_args()

    seeds = args.seeds or ((10, 11) if args.quick else EVAL_SEEDS)
    factor = 0.1 if args.quick else 1.0
    full = factor == 1.0 and tuple(seeds) == EVAL_SEEDS
    suffix = "" if full else ("_quick" if args.quick else "_seeds" + "-".join(map(str, seeds)))
    if args.priority == "low":
        lower_priority()

    specs = build_specs(tuple(seeds), factor)
    ds = load_dataset("covtype")
    print(f"Main result: {len(METHODS)} methods x {len(STREAMS)} streams x {len(seeds)} seeds = "
          f"{len(specs)} runs of {specs[0].horizon:,} rounds on {ds.name}, {args.workers} workers.", flush=True)
    results = run_checkpointed("main_table" + suffix, ds, specs, args.workers)
    drift_period = next(s.drift_period for s in specs if s.label.startswith("C1/"))
    table = write_outputs(summarise(specs, results), suffix, full, drift_period)
    print()
    print(table)
    print(f"Saved results/main_table{suffix}.csv, results/main_table{suffix}.md and results/main_regret{suffix}.png")


if __name__ == "__main__":
    main()

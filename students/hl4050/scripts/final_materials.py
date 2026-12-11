"""Rebuild the paper index, numerical appendix and executive summary from saved tables."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from benchmark_costs import catalogue, record_path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_materials"
REPORTS = ROOT / "reports"
COST_HEADING = "## Computational cost"
FIGURES = {
    "figure_R1": "Figure 1 reproduction with printed and figure-matching readings on C0 and C1",
    "S1_regret": "Cumulative regret on the two paper streams",
    "S2_drift_accuracy": "Accuracy in 20,000-round windows on C1",
    "S3_ladder": "Endpoint regret at each committee ladder rung",
    "S4_ablations": "Endpoint regret after each change to TC",
    "S5_plasticity": "Accuracy of retained and reinitialized networks after rotation",
    "stage2_visits": "Segment regret against visit number on recurrent streams",
    "stage2_return_accuracy": "Accuracy in 1,000-round blocks around a return",
    "stage2_weights": "Member and snapshot weights around a return on one seed",
    "stage2_ablations": "Regret of each SnapBack ablation",
}


def read_json(path):
    return json.loads(path.read_text())


def write_text(path, content):
    """Never publish an incomplete generated report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(content.rstrip() + "\n")
    tmp.replace(path)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def costs():
    specs, excluded = catalogue()
    rows = []
    for name, spec in specs.items():
        path = record_path(spec)
        if path.exists():
            data = read_json(path)
            if (data["rounds"], data["seed"], data["stream"], data["method"]) != (200_000, 10, "C0", name):
                raise ValueError(f"Invalid cost record at {path}")
            rows.append(data)
    return dict(measured=rows, missing=sorted(set(specs) - {r["method"] for r in rows}),
                unavailable=excluded, eligible=len(specs))


def fmt(x, decimals=0):
    return "—" if x is None else f"{float(x):,.{decimals}f}"


def table(names, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|") for c in cells) + " |"
    return "\n".join([line(names), line(["---"] * len(names)), *[line(r) for r in rows]])


def tex(s):
    escaped = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
               "{": r"\{", "}": r"\}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
               chr(92): r"\textbackslash{}", "–": "--"}
    return "".join(escaped.get(c, c) for c in str(s)).replace("—", "--")


def cost_materials(cost):
    chosen = ["method", "stream", "seed", "rounds", "workers", "seconds", "ms_per_round",
              "stored_parameters", "parameter_mb", "peak_rss_mb", "rss_before_mb", "peak_increment_mb", "rss_peak_reset"]
    with (PAPER / "costs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, chosen, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cost["measured"])
    compact = [[r["method"], fmt(r["ms_per_round"], 5), fmt(r["stored_parameters"]),
                fmt(r["peak_rss_mb"], 1)] for r in cost["measured"]]
    labels = ["Method", "ms/round", "Parameters", "Peak RSS (MB)"]
    rows = [labels, *compact]
    latex = [r"\begin{tabular}{lrrr}", r"\toprule", " & ".join(map(tex, rows[0])) + r" \\", r"\midrule"]
    latex.extend(" & ".join(map(tex, r)) + r" \\" for r in rows[1:])
    write_text(PAPER / "costs.tex", "\n".join([*latex, r"\bottomrule", r"\end{tabular}"]))
    note = (f"{len(compact)} of {cost['eligible']} eligible configurations have an isolated 200,000-round C0 "
            "measurement on seed 10. One worker ran each policy after kernel warm-up. Times cover simulation "
            "and its logging. Stored parameters count prediction coefficients, fixed feature projections and "
            "learned voting weights, including active snapshot models. Peak resident memory includes data, "
            "the Python runtime, covariance matrices and training buffers, in decimal MB. The CSV gives the parameter storage in MB, the peak increase during simulation, "
            "RSS immediately before the timed run and whether its high-water mark could be reset.")
    missing = []
    if cost["missing"]:
        missing += ["The following configurations lack timing measurements. " + ", ".join(cost["missing"]) + "."]
    if cost["unavailable"]:
        missing += [f"{k} — {v}" for k, v in cost["unavailable"].items()]
    detail = [COST_HEADING, note, "[Measurements](../paper_materials/costs.csv) · [LaTeX](../paper_materials/costs.tex)"]
    if compact:
        detail.append(table(labels, compact))
    detail.extend(missing)
    excluded_costs = sorted((ROOT / "docs/execution/logs/contended-cost-records").glob("*.json"))
    if excluded_costs:
        affected = ", ".join(read_json(path)["method"] for path in excluded_costs)
        detail.append(f"The first timing for {affected} overlapped an audit and was excluded. "
                      "The table uses the serial replacement measurement. The original record is in "
                      "docs/execution/logs/contended-cost-records.")
    detail.append("The execution ledger records step status, time cuts, interrupted jobs and the SnapBack gate when these reports were built. The delivery README records the subsequent tag and archive verification, and OVERNIGHT_DONE records the finish time. [CSV](../paper_materials/execution_status.csv) · [JSON](../paper_materials/execution_status.json)")
    text = "\n\n".join(detail) + "\n"
    stage2_report = "REPORT_stage2_negative.md" if (ROOT / "configs/stage2_negative.json").exists() else "REPORT_stage2.md"
    for name in ("REPORT_reproduction_final.md", "REPORT_stage1.md", stage2_report):
        p = REPORTS / name
        original = p.read_text().partition("\n" + COST_HEADING + "\n")[0]
        write_text(p, original.rstrip() + "\n\n" + text)


def active_figures(numbers):
    active = {"figure_R1"} if numbers["reproduction"]["complete_cohorts"] else set()
    active.update(numbers["stage1"]["figures"])
    active.update(numbers["stage2"]["figures"])
    labels = {**FIGURES, **numbers["stage1"]["figures"], **numbers["stage2"]["figures"]}
    lines = ["# Figure index", "", "Source files contain the plotted values, including sample size or grouping where applicable.", ""]
    records = []
    for name, desc in labels.items():
        if name not in active:
            records.append([name, desc, "Awaiting eligible trajectories"])
            continue
        for ext in ("csv", "pdf", "png"):
            if not (PAPER / f"{name}.{ext}").is_file():
                raise FileNotFoundError(PAPER / f"{name}.{ext}")
        files = " · ".join(f"[{ext.upper()}]({name}.{ext})" for ext in ("pdf", "png", "csv"))
        records.append([name, desc, files])
    write_text(PAPER / "figure_index.md", "\n".join(lines) + table(["Figure", "Content", "Files"], records))
    return sorted(active)


def logs(state):
    archive = ROOT / "docs/execution"
    names = ["DECISIONS.md", "INVENTORY.md", "PROGRESS.md", "jobs.tsv", "queue.log", "queue.txt"]
    if state.is_dir() and state.resolve() != archive.resolve():
        archive.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = state / name
            if src.is_file():
                shutil.copyfile(src, archive / name)
        if (state / "logs").is_dir():
            for src in (state / "logs").iterdir():
                if src.is_file() and src.suffix in (".log", ".csv"):
                    (archive / "logs").mkdir(exist_ok=True)
                    shutil.copyfile(src, archive / "logs" / src.name)
            excluded_costs = state / "logs/contended-cost-records"
            if excluded_costs.is_dir():
                shutil.copytree(excluded_costs, archive / "logs/contended-cost-records", dirs_exist_ok=True)
    source = archive if archive.exists() else state
    queue = (source / "queue.log").read_text().splitlines() if (source / "queue.log").is_file() else []
    failed = [line for line in queue if re.search(r"\bexit=(?!0(?:\s|$))-?\d+", line)]
    progress = (source / "PROGRESS.md").read_text() if (source / "PROGRESS.md").exists() else ""
    cuts = []
    decision_path = source / "DECISIONS.md"
    if decision_path.is_file():
        for para in decision_path.read_text().split("\n\n"):
            if re.search(r"\b(?:appl(?:y|ied)|invoke[d]?|implement(?:ed)?|use[d]?|taking|activate[d]?)\s+(?:the\s+|time[- ]budget\s+)?cut\s*[1-6]|\bcut\s*[1-6]\b", para, re.I):
                cuts.append(para.strip())
    interrupted = [line for line in queue if re.search(r"\binterrupted\b", line)]
    steps = {}
    for checked, label, detail in re.findall(r"^- \[([ x])\] ([A-E]\d+) (.+)$", progress, re.M):
        status = "complete" if checked == "x" else "not done" if "Not done." in detail else "pending"
        steps[label] = dict(status=status, detail=detail)
    cutfile = ROOT / "configs/overnight_cuts.json"
    cut_register = read_json(cutfile) if cutfile.is_file() else []
    return dict(queue_failures_or_stops=failed, queue_interruptions=interrupted, cut_decisions=cuts,
                cut_register=cut_register, steps=steps, progress=progress)


def execution_materials(data):
    history = data["execution"]
    confirmation = history["steps"].get("D6", {"status": "pending", "detail": "No checklist entry."}).copy()
    if (ROOT / "configs/stage2_negative.json").is_file():
        confirmation["status"] = "gated off"
        confirmation["detail"] = "G1 failed on development seeds. The preregistered rule precluded held-out SnapBack experiments."
    elif not (ROOT / "configs/stage2_frozen.json").is_file():
        confirmation["status"] = "gate incomplete"
        confirmation["detail"] = "Held-out SnapBack experiments require a passing G1 and a committed preregistration."
    history["snapback_confirmation"] = confirmation
    write_json(PAPER / "execution_status.json", history)
    rows = [("Step", k, r["status"], r["detail"]) for k, r in history["steps"].items()]
    rows.append(("Gate", "D6", confirmation["status"], confirmation["detail"]))
    rows.extend(("Time cut", r["number"], "applied" if r["applied"] else "already launched or frozen",
                 f"{r['name']} — {r['reason']} ({r['utc']})") for r in history["cut_register"])
    if not history["cut_register"]:
        rows.extend(("Decision", "", "recorded", line) for line in history["cut_decisions"])
    rows.extend(("Queue", "", "nonzero exit or stop", line) for line in history["queue_failures_or_stops"])
    rows.extend(("Queue", "", "interrupted", line) for line in history["queue_interruptions"])
    labels = ["Record", "ID", "Status", "Detail"]
    with (PAPER / "execution_status.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(labels)
        writer.writerows(rows)
    lines = [r"\begin{tabular}{lllp{0.60\linewidth}}", r"\toprule", " & ".join(labels) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(tex, row)) + r" \\" for row in rows)
    write_text(PAPER / "execution_status.tex", "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]))


def observed_queue(path):
    if not path.exists():
        return {}
    active = {}
    finished = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        stamp, event, name = fields[:3]
        if event == "start":
            active[name] = stamp
        elif event in ("end", "interrupted", "stop"):
            began = active.pop(name, None)
            if began and event == "end" and "exit=0" in fields:
                finished.append((began, stamp))
    if not finished:
        return {}
    first = min(x[0] for x in finished)
    last = max(x[1] for x in finished)
    seconds = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
    return dict(first_start_utc=first, last_finish_utc=last, hours=seconds/3600,
                successful_experiments=len(finished))


def runtime(cost):
    """Estimate full seed jobs using E1 policy timings and configured horizons."""
    from ncb.reproduction import repro_check, repro_final, a6_replay
    from ncb.stage1_experiments import (stage1_core, stage1_singles_c0, stage1_singles_c1,
                                       stage1_f7_f9, stage1_g_tune, stage1_g, SCALE_FILE)
    from ncb.stage2_experiments import tune, references, cal, gate, confirm, baseline
    rates = {r["method"]: r["seconds"] / r["rounds"] for r in cost["measured"]}
    cut_file = ROOT / "configs/overnight_cuts.json"
    applied = {r["number"] for r in read_json(cut_file) if r["applied"]} if cut_file.exists() else set()
    pools = [a6_replay(), repro_check(), repro_final(), stage1_core(), stage1_singles_c0(), tune(), references(), cal()]
    for cut, cohort in ((2, stage1_singles_c1), (3, stage1_f7_f9)):
        if cut not in applied:
            pools.append(cohort())
    if not {1, 6}.intersection(applied):
        pools.append(stage1_g_tune())
    if SCALE_FILE.is_file() and 6 not in applied:
        pools.append(stage1_g())
    if (ROOT / "configs/stage2_discounts.json").is_file():
        pools.append(baseline())
    if (ROOT / "configs/stage2_threshold.json").is_file():
        tuning = ROOT / "logs/snapback_tuning.csv"
        if tuning.exists():
            with tuning.open() as f:
                for row in csv.DictReader(f):
                    pools.append(gate(int(row["configuration"])))
    if (ROOT / "configs/stage2_frozen.json").is_file() and (ROOT / "docs/PREREGISTRATION_stage2.md").exists():
        pools.append(confirm())
    total = 0
    hours = 0.
    counted = 0
    for _, runs in pools:
        for spec in runs:
            total += 1
            name = spec.label.split("/", 1)[-1].split(" nu=")[0].split(" rho=")[0]
            if name in rates:
                hours += spec.horizon * rates[name] / 3600
                counted += 1
    return dict(available_jobs=total, timed_jobs=counted, estimated_worker_hours=hours,
                estimated_hours_11_workers=hours / 11,
                observed_queue=observed_queue(ROOT / "docs/execution/queue.log"))


def summary_tables(data):
    b, c, d = (data[k] for k in ("reproduction", "stage1", "stage2"))
    methods = ["LinUCB", "NB2 (T1)", "NB3 (committee-wide)", "NB2-printed (per model)",
               "NB2-printed (drawn model)", "NB3-printed"]
    endpoints = {(r["method"], r["stream"]):r["mean"] for r in b["points"] if int(r["rounds"]) == 2_500_000}
    first = table(["Reproduction", "C0 regret", "C1 regret"],
                  [[m, fmt(endpoints.get((m, "C0"))), fmt(endpoints.get((m, "C1")))] for m in methods])
    pairs = {(r["stream"],r["reference"]):r for r in c["headline"]["comparisons"]}
    rows = []
    for stream in ("C0", "C1"):
        for ref in ("NB2 (T1)", "NB2-printed (per model)"):
            r = pairs.get((stream, ref), {})
            n = r.get("n", 0)
            interval = f"{fmt(r.get('lo95'))} to {fmt(r.get('hi95'))}" if n > 1 else "—"
            rows.append([stream, ref, n, fmt(r.get("mean")), interval])
    second = table(["TC stream", "Comparator", "Paired seeds", "Regret difference", "95% interval"], rows)
    labels = {"H1": "At least half the return gap closed, C2/C3",
              "H2": "Regret at most 1.02 times TC, C0/C1", "H3": "Lower return regret on C4",
              "H4": "Below the stronger discounted baseline, C2/C3"}
    third = table(["SnapBack", "Criterion", "Outcome"], [[h, text, d["hypotheses"][h]] for h, text in labels.items()])
    return first, second, third


def headlines(data):
    b, c, d = (data[k] for k in ("reproduction", "stage1", "stage2"))
    grouped = {(r["method"], r["stream"]): r for r in b["paired"] if r["reference"] == "LinUCB"}
    results = []
    for method in ("NB2 (T1)", "NB3 (committee-wide)"):
        pieces = []
        for stream in ("C0", "C1"):
            row = grouped.get((method, stream))
            pieces.append(f"{row['mean']:+,.0f} on {stream} ({row['wins']}/10 wins)" if row else f"pending on {stream}")
        results.append(f"{method} minus every-round LinUCB in cumulative regret averaged " + ", ".join(pieces) + ".")
    printed = [r for r in b["paired"] if r["reference"] == "LinUCB" and "printed" in r["method"]]
    if printed:
        better = sum(r["high95"] < 0 for r in printed)
        results.append(f"As printed, {better}/{len(printed)} available committee–stream comparisons beat LinUCB with paired 95% intervals excluding zero.")
    else:
        results.append("The printed committees have no complete paired ten-seed comparison against every-round LinUCB.")
    stage1 = c["headline"]["text"]
    if c["headline"]["verdict"] == "yes":
        count = len(c["headline"]["comparisons"])
        stage1 = f"TC beat every specified baseline on both streams. All {count} paired 95% intervals excluded zero."
    ends = {r["stream"]:r["mean"] for r in c["tables"]["endpoints"] if r["method"]=="TC"
            and r["metric"]=="regret_2500000" and r["n"]==10}
    if set(ends)=={"C0","C1"}:
        stage1 += f" TC averaged {ends['C0']:,.0f} final regret on C0 and {ends['C1']:,.0f} on C1."
    per_arm = {r["stream"] for r in c["tables"]["components"] if r["method"].startswith("F7 ")
               and r["n"]==10 and r["hi95"] is not None and r["hi95"]<0}
    if per_arm=={"C0","C1"}:
        stage1 += " Per-arm voting weights further reduced regret on both streams."
    results.append(stage1)
    stage2 = d["headline"]
    if d["gate_status"]=="failed":
        measured = [r for r in d["gate"] if r["H1_gap_closed"] not in (None,"")
                    and r["H2_regret_ratio"] not in (None,"")]
        if measured:
            best = max(measured, key=lambda r:float(r["H1_gap_closed"]))
            stage2 += (f" Of {len(d['gate'])} configurations, the largest gap closure on C3 was "
                       f"{100*float(best['H1_gap_closed']):.2f}% with configuration {best['configuration']}. "
                       f"Its stationary regret was {float(best['H2_regret_ratio']):.5f} times TC's.")
    results.append(stage2 + " " + ", ".join(f"{h} {v}" for h, v in d["hypotheses"].items()) + ".")
    return results


def documents(data, history):
    rt = data["runtime_estimate"]
    timing = (f"At 11 workers on a 12-core machine, the measured methods project to {rt['estimated_hours_11_workers']:.1f} "
              f"hours of parallel simulation for {rt['timed_jobs']:,} of {rt['available_jobs']:,} "
              "registered trajectories. This estimate scales the 200,000-round C0 measurements by horizon. "
              "Untimed methods, JIT compilation, serial development gates, recurrent stream overhead and reporting add time.")
    if not rt["timed_jobs"]:
        timing = ("The overnight compute allocation was 14 hours plus up to two hours for packaging. "
                  "No isolated timings are available to project the full grid on 12 cores. "
                  "The cost table records coverage. The allocation gives the scheduling limit.")
    observed = rt.get("observed_queue", {})
    if observed:
        timing += (f" In the recorded queue, the first successful experiment started at {observed['first_start_utc']} "
                   f"and the last recorded success finished at {observed['last_finish_utc']}, "
                   f"an elapsed {observed['hours']:.2f} hours. That run reused the archived trajectories.")
    measured_hosts = [r["host"] for r in data["cost"]["measured"] if "host" in r]
    if measured_hosts:
        host = measured_hosts[0]
        timing += f" The timing host exposed {host['logical_cpus']} logical CPUs and reported {host['cpu_model']}."
    first, second, third = summary_tables(data)
    science = data["headlines"]
    stage2_name = "REPORT_stage2_negative.md" if (ROOT / "configs/stage2_negative.json").is_file() else "REPORT_stage2.md"
    doc = f"""# Neural committee contextual bandits

This repository reproduces Figure 1 of Allesiardo, Féraud and Bouneffouf (2014) on Covertype. It compares the paper’s printed greedy-arm update with two previously frozen figure-matching implementations. The extension tests a tracking committee (TC) and a memory of frozen members (SnapBack) on recurring label permutations.

## Results

Endpoint regret is 0.93 times elapsed rounds minus cumulative observed reward. A dash indicates insufficient saved measurements. Ten independent seeds (10–19) share the same stream, initialization and action seed conventions across methods. Each accuracy is the fraction of correct actions in the last 100,000 rounds. The full reports give seed-paired differences, intervals and wins.

{first}

{second}

{third}

{data['stage1']['headline']['text']}

[Reproduction](reports/REPORT_reproduction_final.md) · [Tracking committee](reports/REPORT_stage1.md) · [SnapBack](reports/{stage2_name}) · [Figure index](paper_materials/figure_index.md) · [Key numbers](paper_materials/key_numbers.json)

## Installation and data

Use Python 3.11, a C compiler where binary wheels are unavailable, and a local copy of this repository. The package runs directly from `src`. Run the installation and test commands from the repository root on Linux.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
export PYTHONPATH="$PWD/src"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
```

The archives include the UCI Covertype source table and its integer cache. The source gzip has SHA-256 `614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771`. Ten continuous variables each become five equal-frequency indicators. The original four wilderness and forty soil indicators supply the remaining 44 inputs. Each of the 581,012 contexts has 12 active inputs, one of seven rewarded labels, and one observed reward per action. A fixed shuffle with seed zero precedes the cyclic stream. [UCI data source](https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz)

## Reproducing the tables and figures

Extract `final_repository.zip` and, when supplied separately, `raw_results.zip` into the same directory. Run the following from `neural-committee-bandits/` using the activated environment. The first command reconstructs every table and eligible figure from saved measurements. The second runs the complete named experiments with 11 workers, then the isolated cost measurements and reports.

```bash
PYTHON=python bash scripts/reproduce_all.sh reports
PYTHON=python WORKERS=11 bash scripts/reproduce_all.sh all
```

Completed per-seed checkpoints are reused. For a fresh simulation, use a separate extraction containing the tracked code and dataset with a new empty `results/` directory. To reuse the historical trajectories there, extract `trials_archive.zip` beside the new repository and set `TRIALS_REPO` to the extracted `trials/neuralbandit` directory. Leave that variable unset to recompute these trajectories. Frozen choices and applied time cuts accompany the repository. The driver honors the archived cut register, reruns eligible scale tuning, and uses the documented development grid to resolve missing decisions. To measure costs separately after experiments finish, run `PYTHON=python bash scripts/reproduce_all.sh costs`. [Frozen decisions](docs/execution/DECISIONS.md)

{timing}

## Repository layout

| Course area | Repository code |
| --- | --- |
| algorithms/ | `src/ncb/committee.py`, `linear.py`, `discounted.py` and `neural_baselines.py` |
| models/ | `committee.py` implements the per-arm neural networks, update rules and replay |
| exploration/ | `committee.py` implements EXP3, exponential weights, fixed share and inverse-gap exploration |
| nonstationary/ | `env.py`, `streams.py`, `stage2.py` and `snapback.py` implement drift, memory and references |
| evaluation/ | `src/ncb/runner.py`, experiment definitions in `src/ncb/`, report scripts, `results/` and `paper_materials/` |
| llm/ | Unused. The project uses observed contextual-bandit rewards. |

`configs/` stores digitized points and frozen choices. `tests/` contains kernel invariants and stream parity checks. `docs/reproduction_search.md` traces earlier readings. The execution inventory, decisions and queue logs under `docs/execution/` are snapshots taken before final archiving. The delivery inventory identifies the revision and verified ZIP files.

## Limitations

The paper provides digitized curves and approximate stationary accuracies. Its individual training trajectories are unavailable here. The frequentist intervals quantify variation over the implemented seeds, and comparison against the best member in hindsight reuses those seeds for ranking. The C1 rotations and recurrent streams model permutations of one data set. Stage II confirmation is conditional on its three-seed development gate. Where a budget or failed run prevented an evaluation, the reports identify missing seeds and untested hypotheses.
"""
    write_text(ROOT / "README.md", doc)
    b = data["reproduction"]
    n_all = b["complete_cohorts"] + len(b["missing"])
    a6 = {True:"matches at every checkpoint", False:"differs from the archived path", None:"has no completed comparison"}[b.get("independent_a6_replay_exact")]
    cost = data["cost"]
    cuts = history["cut_decisions"]
    failed = history["queue_failures_or_stops"]
    audit = []
    applied = [r for r in history["cut_register"] if r["applied"]]
    if history["cut_register"]:
        audit.append("Applied time cuts included " + ", ".join(r["name"] for r in applied) + "." if applied else "The ordered cuts examined so far had already launched or frozen and were preserved.")
    elif cuts:
        labels = ["neural scale tuning (use 0.1)", "C1 single-member grid", "F7–F9", "Stage II optional ablations", "C4 and H3", "diagonal neural baselines"]
        ids = sorted({int(i) for line in cuts for i in re.findall(r"\bcut\s*([1-6])\b", line, re.I)})
        audit.append("Time-cut decisions cover " + ", ".join(labels[i-1] for i in ids) + "." if ids else f"{len(cuts)} time-cut decision entries appear in the decision log.")
    if failed:
        affected = sorted(set(re.search(r"\b(?:end|stop)\s+(\S+)", s).group(1) if re.search(r"\b(?:end|stop)\s+(\S+)", s) else s for s in failed))
        audit.append("Nonzero experiment exits or cutoff stops were recorded for " + ", ".join(affected) + ".")
    if not failed:
        audit.append("The queue log contains no recorded nonzero experiment exits.")
    if re.search(r"restart|interrupted", history["progress"], re.I):
        audit.append("The progress log records execution restarts and checkpoint recovery.")
    if not cuts and not history["cut_register"]:
        audit.append("Recorded scope and scheduling decisions are in the decision log.")
    if (ROOT / "docs/execution/logs/test-stage2-retry.log").is_file() and "failed" in (ROOT / "docs/execution/logs/test-stage2-retry.log").read_text().lower():
        audit.append("An early Stage II compilation check failed on boolean-to-float conversion; the later integrated test run records the fix.")
    final = ["# Course project results", "",
             f"The Figure 1 reproduction has {b['complete_cohorts']}/{n_all} full ten-seed method–stream cohorts. The independent stationary seed-10 T1 replay {a6}. The implementation distinguishes the two printed NB2 updates, retains the frozen T1/NB3 settings, and evaluates changes to the tracking committee and memory on prespecified development and evaluation seeds.", "",
             "## Findings", "", *["- " + line for line in science], "",
             "## Execution and scope", "",
             "The archived manifests fixed both linear widths at 0.1. Matching reward trajectories were reused only after source and endpoint checks. Regret is computed from observed rewards against the 0.93 reference. C2/C4 reporting and held-out SnapBack confirmation follow the recorded gate. " + " ".join(audit), "",
             f"Isolated C0 cost measurements cover {len(cost['measured'])}/{cost['eligible']} eligible methods. [Costs](../paper_materials/costs.csv) · [Decisions](../docs/execution/DECISIONS.md) · [Progress and unfinished items](../docs/execution/PROGRESS.md) · [Numerical appendix](../paper_materials/key_numbers.json)", "",
             "## Author actions", "", "Choose a licence, review the repository and data redistribution terms before a GitHub upload, and write the course paper. The reports present both reproduction readings for the authors’ interpretation."]
    write_text(REPORTS / "FINAL_REPORT.md", "\n".join(final))


def build(state):
    b, c, d = [read_json(PAPER / f"{stage}_numbers.json") for stage in ("reproduction", "stage1", "stage2")]
    cost = costs()
    history = logs(state)
    data = dict(reproduction=b, stage1=c, stage2=d, cost=cost, runtime_estimate=runtime(cost))
    decisions = {}
    for pattern in ("stage1_*.json", "stage2_*.json"):
        for path in sorted((ROOT / "configs").glob(pattern)):
            decisions[path.stem] = read_json(path)
    for name in ("a6_verification", "repro_check_gate"):
        path = ROOT / "results" / (name + ".json")
        if path.is_file():
            decisions[name] = read_json(path)
    data["frozen_choices_and_development_checks"] = decisions
    data["execution"] = {k:v for k, v in history.items() if k != "progress"}
    data["headlines"] = headlines(data)
    data["figures"] = active_figures(data)
    execution_materials(data)
    cost_materials(cost)
    write_json(PAPER / "key_numbers.json", data)
    documents(data, history)
    # Captures the exact Python environment used to render these artifacts.
    locked = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
    write_text(ROOT / "requirements-lock.txt", locked.stdout)
    return data

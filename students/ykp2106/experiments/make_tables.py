"""Paper tables (booktabs LaTeX) generated from the saved results, plus a snapshot of the summary markdown files.

Reads only results/ (reproduction_report.json, routing/summary.json, routing_ablations/summary.json).

    python experiments/make_tables.py [--smoke]

Writes paper/tables/{reproduction,routing_main,ablations,shift}.tex and copies the three summary .md files to
paper/results/. With --smoke / SMOKE=1 everything goes under results/smoke_tables/ instead, never under paper/.
Output is deterministic (no timestamps). Paper target values come from experiments/check_reproduction.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.check_reproduction import (ACCURACY_TARGETS, ALGOS, REGRET_RANGE, REGRET_RANGE_ALGOS,  # noqa: E402
                                            REGRET_TARGETS, STAT)
from experiments.plot_routing import ROUTERS, check_complete  # noqa: E402
from experiments.plot_style import METHOD_STYLE  # noqa: E402

REFERENCES = ("always_cheap", "always_mid", "always_exp", "nb2", "nb3", "random", "oracle")
QS = ("b0.25", "b0.50", "b0.75")
# Ablation variant key -> LaTeX label (order = table order)
ABLATION_LABELS = (("default", "Default CA-NB2"), ("eta_small", "Step size $\\eta = 0.001$"),
                   ("eta_large", "Step size $\\eta = 0.1$"), ("single_nb1", "Single NB model (NB1)"),
                   ("committee_nb3", "Per-arm committees (NB3)"), ("cat_only", "Category features only"),
                   ("gamma_0.05", "Exploration $\\gamma = 0.05$"), ("exp3_correctness", "EXP3 reward: correctness"))
OFF_LABELS = {"ca_nb2_fixed_0.25": "Controller off, fixed $\\lambda = 0.25$ ($\\lambda_{\\max} = \\lambda$)",
              "controller_off_fair": "Controller off, fixed $\\lambda = 0.25$ ($\\lambda_{\\max} = 2$, as controller)"}
SHIFT_ROWS = ("ca_nb2", "ca_nb3", "ca_linucb", "oracle")

_ESC = {"&": "\\&", "%": "\\%", "_": "\\_", "#": "\\#", "$": "\\$"}


def tex_escape(text: str) -> str:
    return "".join(_ESC.get(c, c) for c in text)


def _label(key: str) -> str:
    return tex_escape(METHOD_STYLE[key]["label"])


# ---------------------------------------------------------------------------------------------- number formatting
def _num(x: float, nd: int, signed: bool = False) -> str:
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        s = f"{0:.{nd}f}" if float(s) == 0 else "$-$" + s[1:]  # no "-0.0"
    elif signed and float(s) != 0:
        s = "$+$" + s
    return s


def fmt_pm(mean: float, half: float, nd: int, signed: bool = False) -> str:
    """'77.2 {\\scriptsize$\\pm$0.2}': mean and 95% CI half-width, both rounded to nd decimals."""
    return f"{_num(mean, nd, signed)} {{\\scriptsize$\\pm${_num(abs(half), nd)}}}"


def _pm(d: dict | None, nd: int, scale: float = 1.0, signed: bool = False) -> str:
    if not d or d.get("mean") is None:  # e.g. the shift windows of a short smoke run
        return "--"
    return fmt_pm(d["mean"] * scale, (d.get("ci") or 0.0) * scale, nd, signed)


def _plain(d: dict, nd: int) -> str:
    """Deterministic references (static policies, Oracle) have no seed variance: print the value without a CI."""
    return _num(d["mean"], nd) if (d.get("ci") or 0.0) < 1e-9 else _pm(d, nd)


def _warn_block(warnings) -> str:
    return "".join(f"% WARNING: {w}\n" for w in warnings)


def _table(env: str, body: str, caption: str, label: str, warnings) -> str:
    return (_warn_block(warnings) + f"\\begin{{{env}}}[tp]\n\\centering\n\\small\n{body}\n"
            f"\\caption{{{caption}}}\n\\label{{tab:{label}}}\n\\end{{{env}}}\n")


# ---------------------------------------------------------------------------------------------- Table 1
def table_reproduction(rep: dict, warnings=()) -> str:
    """Stationary Covertype: accuracy over the last 100k steps and regret at T, ours vs. the paper (no pass/fail)."""
    none = {"n": 0, "mean": None, "ci": None, "diff": None}
    n = {rep["accuracy"].get(a, none)["n"] for a in ALGOS} - {0}
    seeds = f"{max(n)}" if n else "?"
    lo, hi = REGRET_RANGE
    lines = []
    for a in ALGOS:
        acc = rep["accuracy"].get(a, none)  # Random is absent from some (smoke) reports
        reg = rep["regret"].get(f"{STAT}/{a}", none)
        ours = _pm(acc, 1, 100) if acc["mean"] is not None else "--"
        tgt, diff = ACCURACY_TARGETS.get(a), acc["diff"]
        paper = "--" if tgt is None else f"{100 * tgt:.0f}"
        delta = "--" if diff is None else _num(100 * diff, 1, True)
        oreg = _pm(reg, 3, 1e-6) if reg["mean"] is not None else "--"
        if (STAT, a) in REGRET_TARGETS:
            preg = f"{REGRET_TARGETS[(STAT, a)] / 1e6:.2f}"
        elif a in REGRET_RANGE_ALGOS:
            preg = f"{lo / 1e6:.2f}--{hi / 1e6:.2f}"
        else:
            preg = "--"
        lines.append(f"{_label(a)} & {ours} & {paper} & {delta} & {oreg} & {preg} \\\\")
    body = ("\\begin{tabular}{lrrrrr}\n\\toprule\n"
            " & \\multicolumn{3}{c}{Accuracy, last 100k steps (\\%)} & \\multicolumn{2}{c}{Regret at $T$ ($\\times 10^6$)} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
            "Algorithm & Ours & Paper & $\\Delta$ (pts) & Ours & Paper \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")
    cap = (f"Reproduction on stationary Covertype (mean $\\pm$ 95\\% CI over {seeds} seeds). $\\Delta$ is our accuracy minus the "
           "paper's, in percentage points; the paper states no tolerance, so gaps are reported without a verdict. Paper "
           "regret values are read off the paper's Figure~1 and ranges are given as such. Random has no reported accuracy.")
    return _table("table*", body, cap, "reproduction", warnings)  # six columns: too wide for one sigconf column


# ---------------------------------------------------------------------------------------------- Table 2
def table_routing_main(summ: dict, warnings=()) -> str:
    """IID routing: the four budget routers at q in {0.25, 0.5, 0.75}, then budget-free references."""
    tab = summ["tables"]["iid"]
    seeds = max(r["seeds"] for q in QS for r in tab[q]["rows"].values())
    qvals = [tab[q]["q"] for q in QS]
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{$q = {qv:g}$}}" for qv in qvals)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3))
    rows = []
    for k in ROUTERS:
        cells = []
        for q in QS:
            r = tab[q]["rows"][k]
            cells += [_pm(r["accuracy_pct"], 1), _pm(r["budget_pct"], 1), _pm(r["gain_pts"], 1, signed=True)]
        rows.append(f"{_label(k)} & " + " & ".join(cells) + " \\\\")
    mid = tab["b0.50"]["rows"]  # budget-free references are identical at every q
    refs = []
    for k in REFERENCES:
        r = mid[k]
        refs.append(f"{_label(k)} & \\multicolumn{{3}}{{c}}{{{_plain(r['accuracy_pct'], 1)}}} & "
                    f"\\multicolumn{{3}}{{c}}{{{_plain(r['mean_cost'], 3)}}} \\\\")
    body = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
            f" & {head} \\\\\n{cm}\n"
            "Router & Acc.\\ (\\%) & Budget (\\%) & Gain & Acc.\\ (\\%) & Budget (\\%) & Gain & Acc.\\ (\\%) & Budget (\\%) & Gain \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\midrule\n"
            " & \\multicolumn{3}{c}{Accuracy (\\%)} & \\multicolumn{3}{c}{Mean normalized cost} & & & \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
            + "\n".join(refs) + "\n\\bottomrule\n\\end{tabular}")
    cap = (f"Routing on the i.i.d.\\ RouterBench stream (mean $\\pm$ 95\\% CI over {seeds} seeds). For each budget fraction $q$: accuracy, "
           "spend as a percentage of the budget, and gain in accuracy points over the always-GPT-3.5/GPT-4 mix that spends the same amount. "
           "Lower block: budget-free references (cost is normalized to always-GPT-4; NB2/NB3 are the context-free learners with no budget).")
    return _table("table*", body, cap, "routing_main", warnings)


# ---------------------------------------------------------------------------------------------- Table 3
def table_ablations(abl: dict, warnings=()) -> str:
    """Ablations at q = 0.5 (paired change vs. default CA-NB2) and controller on/off at q = 0.25."""
    byname = {r["variant"].split(" (")[0]: r for r in abl["ablation_rows"]}
    seeds = max(r["seeds"] for r in abl["ablation_rows"])
    rows = [f"{lab} & {_pm(byname[k]['delta_acc'], 1, signed=True)} & {_pm(byname[k]['budget_pct'], 1)} \\\\"
            for k, lab in ABLATION_LABELS if k in byname]
    block1 = ("\\begin{tabular}{lrr}\n\\toprule\nVariant & $\\Delta$ acc.\\ (pts) & Budget (\\%) \\\\\n\\midrule\n"
              + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    off = [r for r in abl["controller_on_off"] if r["fixed"] in OFF_LABELS]
    rows2 = []
    if off:
        on = off[0]
        rows2.append(f"CA-NB2, controller on & {_pm(on['on_acc'], 1)} & {_pm(on['on_cost'], 3)} & -- \\\\")
    for r in off:
        rows2.append(f"{OFF_LABELS[r['fixed']]} & {_pm(r['fixed_acc'], 1)} & {_pm(r['fixed_cost'], 3)} & "
                     f"{_pm(r['delta_acc'], 1, signed=True)} \\\\")
    block2 = ("\\begin{tabular}{lrrr}\n\\toprule\nVariant ($q = 0.25$) & Acc.\\ (\\%) & Mean cost & "
              "$\\Delta$ acc.\\ on $-$ off (pts) \\\\\n\\midrule\n" + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}")
    cap = (f"Ablations of CA-NB2 on the i.i.d.\\ stream (mean $\\pm$ 95\\% CI over {seeds} seeds). Top: $q = 0.5$; $\\Delta$ acc.\\ is the "
           "paired change in accuracy points relative to the default CA-NB2, and budget is spend as a percentage of the budget. "
           "Bottom: the budget controller against a fixed $\\lambda$ at $q = 0.25$; the last column is the paired accuracy of "
           "the controller minus the fixed-$\\lambda$ variant, so a negative value means the controller is worse. "
           "The two controller-off rows differ only in the EXP3 reward scale ($\\lambda_{\\max}$); the second uses the same scale as the "
           "controller and is the fair comparison.")
    # Long controller-off row labels: too wide for one sigconf column.
    return _table("table*", block1 + "\n\n\\medskip\n\n" + block2, cap, "ablations", warnings)


# ---------------------------------------------------------------------------------------------- Table 4
def table_shift(abl: dict, warnings=()) -> str:
    """Topic-shift stream: accuracy before / after the midpoint at q = 0.5; CA-NB2 spend per half at each q."""
    win = abl["shift_windows"]
    seeds = max(r["seeds"] for q in QS for r in win[q]["rows"].values())
    rows = [f"{_label(k)} & {_pm(win['b0.50']['rows'][k]['acc_pre'], 1)} & {_pm(win['b0.50']['rows'][k]['acc_post'], 1)} & "
            f"{_pm(win['b0.50']['rows'][k]['change'], 1, signed=True)} \\\\" for k in SHIFT_ROWS]
    block1 = ("\\begin{tabular}{lrrr}\n\\toprule\n$q = 0.5$ & Before (\\%) & After (\\%) & Change (pts) \\\\\n\\midrule\n"
              + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
    rows2 = [f"{win[q]['q']:g} & {_pm(win[q]['rows']['ca_nb2']['budget_half1'], 1)} & "
             f"{_pm(win[q]['rows']['ca_nb2']['budget_half2'], 1)} \\\\" for q in QS]
    block2 = ("\\begin{tabular}{lrr}\n\\toprule\nCA-NB2, $q$ & First half (\\%) & Second half (\\%) \\\\\n\\midrule\n"
              + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}")
    cap = (f"Topic-shift stream (mean $\\pm$ 95\\% CI over {seeds} seeds). Top: accuracy before and after the midpoint, where the "
           "topic mix changes, with the change in points, at $q = 0.5$. Bottom: CA-NB2 spend in each half as a percentage of that half's "
           "budget share (100\\% is on pace).")
    return _table("table", block1 + "\n\n\\medskip\n\n" + block2, cap, "shift", warnings)


# ---------------------------------------------------------------------------------------------- completeness, build, IO
def _check_reproduction(rep: dict, n_rep: int) -> list[str]:
    warns = []
    if rep.get("missing"):
        warns.append(f"{len(rep['missing'])} run(s) missing, e.g. {rep['missing'][0]}")
    if rep.get("smoke"):
        warns.append("these are smoke results, not the full study")
    for k, n in rep.get("seeds_found", {}).items():
        if n < n_rep:
            warns.append(f"{k}: {n}/{n_rep} seeds")
    return warns


def _check_ablations(abl: dict, n_abl: int) -> list[str]:
    extra = {"smoke": abl.get("smoke"), "missing": abl.get("missing"), "ablation_rows": abl["ablation_rows"],
             "shift_tables": abl["shift_windows"]}
    warns = check_complete(extra, n_abl)
    onoff = [dict(r, variant=r["fixed"]) for r in abl["controller_on_off"]]
    warns += [w for w in check_complete({"ablation_rows": onoff}, n_abl)]
    return list(dict.fromkeys(warns))


def build_tables(rep: dict, summ: dict, abl: dict, n_rep: int, n_main: int, n_abl: int) -> tuple[dict[str, str], list[str]]:
    """Return ({table name: LaTeX}, warning lines). A table whose source is incomplete starts with '% WARNING:' lines."""
    w_rep = [f"[reproduction] {w}" for w in _check_reproduction(rep, n_rep)]
    w_main = [f"[routing] {w}" for w in check_complete(summ, n_main)]
    w_abl = [f"[ablations] {w}" for w in _check_ablations(abl, n_abl)]
    tables = {"reproduction": table_reproduction(rep, w_rep), "routing_main": table_routing_main(summ, w_main),
              "ablations": table_ablations(abl, w_abl), "shift": table_shift(abl, w_abl)}
    return tables, w_rep + w_main + w_abl


def copy_snapshots(files: dict[str, Path], dest: Path) -> list[Path]:
    """Copy each source file to dest/<name>; returns the written paths in order."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name, src in files.items():
        shutil.copyfile(src, dest / name)
        out.append(dest / name)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repro-config", type=Path, default=Path("experiments/configs/reproduction.yaml"))
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/extension.yaml"))
    ap.add_argument("--ablation-config", type=Path, default=Path("experiments/configs/extension_ablations.yaml"))
    args = ap.parse_args(argv)
    smoke = args.smoke or os.environ.get("SMOKE") == "1"
    rcfg, cfg, acfg = (yaml.safe_load(p.read_text()) for p in (args.repro_config, args.config, args.ablation_config))
    rep_dir = Path(rcfg["smoke"]["results_dir"] if smoke else "results")
    main_dir = Path(cfg["smoke"]["results_dir"] if smoke else cfg.get("results_dir", "results/routing"))
    abl_dir = Path(acfg["smoke"]["results_dir"] if smoke else acfg["results_dir"])
    seeds = lambda c: len(c["smoke"]["seeds"] if smoke else c["seeds"])  # noqa: E731
    rep = json.loads((rep_dir / "reproduction_report.json").read_text())
    summ = json.loads((main_dir / "summary.json").read_text())
    abl = json.loads((abl_dir / "summary.json").read_text())
    tables, warns = build_tables(rep, summ, abl, seeds(rcfg), seeds(cfg), seeds(acfg))
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    root = Path("results/smoke_tables") if smoke else Path("paper")
    tdir = root / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    for name, tex in tables.items():
        (tdir / f"{name}.tex").write_text(tex)
        print(f"wrote {tdir / name}.tex")
    snaps = copy_snapshots({"reproduction_report.md": rep_dir / "reproduction_report.md",
                            "routing_summary.md": main_dir / "summary.md",
                            "routing_ablations_summary.md": abl_dir / "summary.md"}, root / "results")
    for p in snaps:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

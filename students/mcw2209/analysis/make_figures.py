"""results/ -> figures/*.{pdf,png} and tables/*.tex, tables/macros.tex, tables/summary.json.

    python analysis/make_figures.py                       # read results/, write figures/ and tables/
    python analysis/make_figures.py --results /tmp/smoke  # any results tree
    python analysis/make_figures.py --recovery-window 10000 --recovery-tol 0.02

Every number in the paper must come from here: tables are \\input{} fragments, and
scalars used in the text are macros in tables/macros.tex (e.g. \\accNBtwoStationary).
Sections whose results are missing are skipped with a message, so this also works
on a partial sweep. Cells built from fewer seeds than expected are marked with ^{(n)}.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from bandits.committee import model_grid  # noqa: E402
from env.metrics import recovery_times  # noqa: E402

# ----------------------------------------------------------------------------- style
# Reference palette (dataviz skill, light mode). Slots 1-6 validated together:
# adjacent CVD dE >= 9.1, normal-vision >= 19.6. Slots 3-5 sit below 3:1 contrast,
# so every figure has a companion table and lines also differ by dash pattern.
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
COLOR = {"nb2": "#2a78d6", "nb3": "#eb6834", "linucb": "#1baf7a", "lints": "#eda100",
         "banditron": "#e87ba4", "nb1": "#008300"}
DASH = {"nb2": "-", "nb3": (0, (5, 1.5)), "linucb": (0, (1, 1.2)), "lints": (0, (4, 1.5, 1, 1.5)),
        "banditron": (0, (2, 1.5)), "nb1": (0, (6, 2, 1, 2))}
LABEL = {"nb1": "NB1", "nb2": "NB2", "nb3": "NB3", "linucb": "LinUCB", "lints": "Linear TS",
         "banditron": "Banditron"}
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
PAPER_ACC = {"nb2": 76, "nb3": 73, "linucb": 72, "lints": 73, "banditron": 57}
FULL_W, COL_W = 7.0, 3.33  # ACM sigconf text / column width, inches

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "lines.linewidth": 1.3, "legend.frameon": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


# --------------------------------------------------------------------------- loading
class Results:
    def __init__(self, root: Path):
        self.root = root

    def runs(self, exp: str, run: str) -> list[dict]:
        d = self.root / exp / run
        out = []
        for j in sorted(d.glob("*.json"), key=lambda p: int(p.stem)):
            rec = json.loads(j.read_text())
            rec["_dir"] = d
            out.append(rec)
        return out

    def has(self, exp: str, run: str) -> bool:
        return bool(self.runs(exp, run))

    def summary(self, exp: str, run: str, key: str) -> dict[int, float]:
        return {r["seed"]: float(r["summary"][key]) for r in self.runs(exp, run)}

    def curves(self, exp: str, run: str, col: str, every: int = 10, origin: bool = False
               ) -> tuple[np.ndarray, np.ndarray]:
        """(steps, values[n_seeds, n_steps]) on the steps common to all seeds, thinned by `every`
        (first and last kept). origin=True prepends (0, 0), for cumulative quantities."""
        frames = []
        for r in self.runs(exp, run):
            df = pd.read_csv(r["_dir"] / f"{r['seed']}.csv", usecols=["step", col])
            frames.append(df.set_index("step")[col])
        if not frames:
            raise MissingResults(f"{exp}/{run}")
        df = pd.concat(frames, axis=1, join="inner")
        if len(df) > 3 * every:
            idx = sorted(set(range(0, len(df), every)) | {len(df) - 1})
            df = df.iloc[idx]
        steps, vals = df.index.to_numpy(), df.to_numpy().T
        if origin:
            steps = np.concatenate([[0], steps])
            vals = np.concatenate([np.zeros((len(vals), 1)), vals], axis=1)
        return steps, vals

    def rewards(self, rec: dict) -> np.ndarray:
        with np.load(rec["_dir"] / f"{rec['seed']}.npz") as z:
            return z["rewards"]


class MissingResults(Exception):
    pass


def need(res: Results, *pairs: tuple[str, str]) -> None:
    missing = [f"{e}/{r}" for e, r in pairs if not res.has(e, r)]
    if missing:
        raise MissingResults(", ".join(missing))


# ----------------------------------------------------------------------- formatting
def mstd(values) -> tuple[float, float, int]:
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def pm(values, scale=1.0, digits=1, expected=10, signed=False) -> str:
    m, s, n = mstd(values)
    if n == 0:
        return "--"
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    txt = f"{f.format(m * scale)} $\\pm$ {s * scale:.{digits}f}"
    return txt + (f"$^{{({n})}}$" if n < expected else "")


def paired(a: dict, b: dict) -> list[float]:
    """b - a over seeds present in both."""
    return [b[s] - a[s] for s in sorted(set(a) & set(b))]


DIGITS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
          "7": "seven", "8": "eight", "9": "nine"}


def macro_name(*parts: str) -> str:
    s = "".join(p[:1].upper() + p[1:] for p in parts)
    s = "".join(DIGITS.get(c, c) for c in s)
    s = re.sub(r"[^A-Za-z]", "", s)
    return s[:1].lower() + s[1:]


class Out:
    def __init__(self, fig_dir: Path, tab_dir: Path):
        self.fig_dir, self.tab_dir = fig_dir, tab_dir
        fig_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        self.macros: dict[str, str] = {}
        self.summary: dict = {}
        self.made: list[str] = []

    def fig(self, fig, name: str) -> None:
        fig.savefig(self.fig_dir / f"{name}.pdf")
        fig.savefig(self.fig_dir / f"{name}.png", dpi=220)
        plt.close(fig)
        self.made.append(f"figures/{name}.pdf")

    def table(self, name: str, body: str) -> None:
        (self.tab_dir / f"{name}.tex").write_text(
            f"% Generated by analysis/make_figures.py from results/. Do not edit.\n{body}\n")
        self.made.append(f"tables/{name}.tex")

    def macro(self, name: str, value: float | str, fmt: str = "{:.1f}") -> None:
        new = value if isinstance(value, str) else (fmt.format(value) if np.isfinite(value) else "--")
        if self.macros.get(name, new) != new:  # same run listed twice is fine; a clash is not
            raise ValueError(f"macro \\{name} defined twice")
        self.macros[name] = new

    def write_meta(self) -> None:
        lines = ["% Generated by analysis/make_figures.py from results/. Do not edit."]
        lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(self.macros.items())]
        (self.tab_dir / "macros.tex").write_text("\n".join(lines) + "\n")
        (self.tab_dir / "summary.json").write_text(json.dumps(self.summary, indent=2, default=float))


def tabular(cols: str, header: list[str], rows: list[list[str]], midrules: tuple[int, ...] = (),
            pre_header: str = "") -> str:
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
    if pre_header:
        lines.append(pre_header)
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- helpers
def step_axis(ax) -> None:
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(mfmt)


def kfmt(x, _pos=None) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e6:
        return f"{x / 1e6:g}M"
    return f"{x / 1e3:g}k" if abs(x) >= 1e3 else f"{x:g}"


def mfmt(x, _pos=None) -> str:
    return f"{x / 1e6:g}M" if x else "0"


def band(ax, steps, vals, color, dash, label=None, lw=1.3):
    m = vals.mean(0)
    ax.plot(steps, m, color=color, linestyle=dash, lw=lw, label=label, solid_capstyle="round")
    if len(vals) > 1:
        s = vals.std(0, ddof=1)
        ax.fill_between(steps, m - s, m + s, color=color, alpha=0.15, lw=0)


def drift_lines(ax, recs: list[dict]) -> None:
    env = recs[0]["config"]["env"]
    if env.get("drift_every"):
        for d in range(env["drift_every"], env["horizon"], env["drift_every"]):
            ax.axvline(d, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=0)


def end_label(ax, steps, vals, text, color=INK2):
    """Queue a direct label at a line's end; place_end_labels() draws them without overlap."""
    ax.__dict__.setdefault("_end_labels", []).append((steps[-1], float(vals.mean(0)[-1]), text, color))


def place_end_labels(ax, min_gap_frac: float = 0.08) -> None:
    labels = sorted(ax.__dict__.pop("_end_labels", []), key=lambda t: t[1])
    if not labels:
        return
    lo, hi = ax.get_ylim()
    gap = min_gap_frac * (hi - lo)
    ys = [t[1] for t in labels]
    for i in range(1, len(ys)):  # push upward until separated
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0.0, ys[-1] - (hi - gap / 2))  # keep inside the axes
    ys = [y - shift for y in ys]
    for (x, _, text, color), y in zip(labels, ys):
        ax.annotate(text, (x, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6,
                    color=color, annotation_clip=False)


def drift_steps_of(rec: dict) -> list[int]:
    env = rec["config"]["env"]
    de = env.get("drift_every")
    return list(range(de, env["horizon"], de)) if de else []


# ======================================================================== sections
REPRO = ["nb2", "nb3", "linucb", "lints", "banditron"]
E1, E2, E3, E4, E5, E5B = ("exp1_reproduction", "exp2_original_vs_pp", "exp3_leave_one_out",
                           "exp4_importance_weighting", "exp5_single_vs_committee", "exp5b_best_single")
E2B = "exp2b_pp_no_schedule"


def fig_reproduction(res: Results, out: Out) -> None:
    """Figure 1 of the paper: cumulative regret (0.93 oracle), stationary and drift."""
    need(res, *[(E1, a) for a in REPRO])
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3), sharey=True)
    for ax, setting in zip(axes, ["", "_drift"]):
        recs = None
        for a in REPRO:
            if not res.has(E1, a + setting):
                continue
            steps, vals = res.curves(E1, a + setting, "regret_oracle93", origin=True)
            band(ax, steps, vals, COLOR[a], DASH[a], LABEL[a])
            recs = recs or res.runs(E1, a + setting)
        if recs is None:
            continue
        ax.plot(steps, (0.93 - 1 / 7) * steps, color=MUTED, lw=0.9, ls=(0, (1, 2)), label="Random")
        drift_lines(ax, recs)
        de = recs[0]["config"]["env"].get("drift_every")
        ax.set_title("Stationary" if not de else f"Label rotation every {kfmt(de)} steps", loc="left", color=INK)
        ax.set_xlabel("Step")
        step_axis(ax)
        ax.yaxis.set_major_formatter(kfmt)
        ax.set_xlim(0, steps[-1])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Cumulative regret vs. 93% oracle")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.06), handlelength=2.6)
    out.fig(fig, "fig1_reproduction_regret")


def tab_reproduction(res: Results, out: Out) -> None:
    need(res, (E1, "nb2"))
    rows, data = [], {}
    names = REPRO + ["nb2_iwtrue", "nb3_iwtrue"]
    for a in names:
        base = a.replace("_iwtrue", "")
        exp_n = 3 if "iwtrue" in a else 10
        label = LABEL[base] + (" (1/$P$ IW)" if "iwtrue" in a else "")
        paper = f"{PAPER_ACC[base]}" if "iwtrue" not in a else "--"
        row = [label, paper]
        for setting, key in [("", "stationary"), ("_drift", "drift")]:
            acc = res.summary(E1, a + setting, "final_accuracy")
            reg = res.summary(E1, a + setting, "regret_oracle93")
            row += [pm(acc.values(), 100, 1, exp_n), pm(reg.values(), 1e-3, 0, exp_n)]
            m_acc, s_acc, n = mstd(acc.values())
            data[f"{a}_{key}"] = {"acc_mean": m_acc, "acc_std": s_acc, "n": n,
                                  "regret93_mean": mstd(reg.values())[0]}
            out.macro(macro_name("acc", a, key), 100 * m_acc)
            out.macro(macro_name("accStd", a, key), 100 * s_acc)
            out.macro(macro_name("regret", a, key), mstd(reg.values())[0] / 1e3, "{:.0f}")
        if "iwtrue" not in a:
            out.macro(macro_name("accDiffPaper", a), 100 * data[f"{a}_stationary"]["acc_mean"] - PAPER_ACC[base],
                      "{:+.1f}")
        rows.append(row)
    pre = (" & & \\multicolumn{2}{c}{Stationary} & \\multicolumn{2}{c}{Drift} \\\\\n"
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}")
    body = tabular("lrrrrr", ["Algorithm", "Paper acc.", "Acc. (\\%)", "Regret (k)", "Acc. (\\%)", "Regret (k)"],
                   rows, midrules=(len(REPRO),), pre_header=pre)
    out.table("tab_reproduction", body)
    out.summary["reproduction"] = data


PP_SOURCES = {  # algorithm -> (original exp/run, ++ exp/run)
    "nb1": ((E2, "nb1"), (E2, "nb1pp")),
    "nb2": ((E1, "nb2"), (E2, "nb2pp")),
    "nb3": ((E1, "nb3"), (E2, "nb3pp")),
}
# ++ without the inverse_sqrt LR schedule. Added after the leave-one-out ablation showed the
# schedule was the most harmful component under drift (post hoc; the paper must say so).
NOSCHED = {"nb1": (E3, "minus_schedule"), "nb2": (E2B, "nb2pp_nosched"), "nb3": (E2B, "nb3pp_nosched")}
NOSCHED_DASH = (0, (1, 1.2))


def fig_pp(res: Results, out: Out) -> None:
    """H1/H2: original vs ++ cumulative regret, per algorithm, stationary and drift."""
    need(res, *[src for pair in PP_SOURCES.values() for src in pair])
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.6), sharex=True)
    for col, (a, (orig, pp)) in enumerate(PP_SOURCES.items()):
        for row, setting in enumerate(["", "_drift"]):
            ax = axes[row, col]
            for (exp, run), dash, tag in [(orig, (0, (4, 2)), "original"), (pp, "-", "++"),
                                          (NOSCHED[a], NOSCHED_DASH, "no sched.")]:
                if not res.has(exp, run + setting):
                    continue
                steps, vals = res.curves(exp, run + setting, "regret_oracle93", origin=True)
                band(ax, steps, vals, COLOR[a], dash)
                end_label(ax, steps, vals, tag)
                if tag == "++":
                    drift_lines(ax, res.runs(exp, run + setting))
            ax.set_title(f"{LABEL[a]} - {'stationary' if not setting else 'drift'}", loc="left")
            step_axis(ax)
            ax.yaxis.set_major_formatter(kfmt)
            ax.set_ylim(bottom=0)
            if row == 1:
                ax.set_xlabel("Step")
            if col == 0:
                ax.set_ylabel("Regret vs. 93% oracle")
            place_end_labels(ax)
    handles = [plt.Line2D([], [], color=INK2, ls=(0, (4, 2))), plt.Line2D([], [], color=INK2, ls="-"),
               plt.Line2D([], [], color=INK2, ls=NOSCHED_DASH, lw=1.6)]
    fig.legend(handles, ["original (SGD)", "++ (full)", "++ without LR schedule"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.04))
    fig.subplots_adjust(hspace=0.45, wspace=0.58)
    out.fig(fig, "fig2_original_vs_pp_regret")


def tab_pp(res: Results, out: Out) -> None:
    need(res, *[src for pair in PP_SOURCES.values() for src in pair])
    rows, data = [], {}
    for a, (orig, pp) in PP_SOURCES.items():
        row = [LABEL[a]]
        for setting, key in [("", "stationary"), ("_drift", "drift")]:
            ao = res.summary(orig[0], orig[1] + setting, "final_accuracy")
            ap = res.summary(pp[0], pp[1] + setting, "final_accuracy")
            ro = res.summary(orig[0], orig[1] + setting, "regret_oracle93")
            rp = res.summary(pp[0], pp[1] + setting, "regret_oracle93")
            dacc = paired(ao, ap)
            dreg = [100 * d / ro[s] for d, s in zip(paired(ro, rp), sorted(set(ro) & set(rp)))]
            wins = sum(d > 0 for d in dacc)
            row += [pm(ao.values(), 100), pm(ap.values(), 100), pm(dacc, 100, 1, signed=True),
                    pm(dreg, 1, 1, signed=True), f"{wins}/{len(dacc)}"]
            data[f"{a}_{key}"] = {"acc_orig": mstd(ao.values())[0], "acc_pp": mstd(ap.values())[0],
                                  "dacc_mean": mstd(dacc)[0], "dreg_pct_mean": mstd(dreg)[0], "wins": wins}
            out.macro(macro_name("accPP", a, key), 100 * mstd(ap.values())[0])
            out.macro(macro_name("dAccPP", a, key), 100 * mstd(dacc)[0], "{:+.1f}")
            out.macro(macro_name("dRegretPP", a, key), mstd(dreg)[0], "{:+.1f}")
        rows.append(row)
    pre = (" & \\multicolumn{5}{c}{Stationary} & \\multicolumn{5}{c}{Drift} \\\\\n"
           "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}")
    hdr = ["", "Orig.", "++", "$\\Delta$acc", "$\\Delta$reg (\\%)", "Wins"] * 1
    hdr = hdr + hdr[1:]
    out.table("tab_original_vs_pp", tabular("l" + "rrrrr" * 2, hdr, rows, pre_header=pre))
    out.summary["original_vs_pp"] = data


def fig_drift_rolling(res: Results, out: Out) -> None:
    """H2: rolling 10k-step accuracy through the drifts, original vs ++."""
    need(res, *[(e, r + "_drift") for pair in PP_SOURCES.values() for e, r in pair])
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.9), sharey=True)
    for ax, (a, (orig, pp)) in zip(axes, PP_SOURCES.items()):
        for (exp, run), dash, tag in [(orig, (0, (4, 2)), "original"), (pp, "-", "++"),
                                      (NOSCHED[a], NOSCHED_DASH, "++ no sched.")]:
            if not res.has(exp, run + "_drift"):
                continue
            steps, vals = res.curves(exp, run + "_drift", "rolling_acc", every=5)
            band(ax, steps, 100 * vals, COLOR[a], dash, lw=1.4 if dash == NOSCHED_DASH else 1.0)
        drift_lines(ax, res.runs(pp[0], pp[1] + "_drift"))
        ax.set_title(LABEL[a], loc="left")
        step_axis(ax)
        ax.set_xlabel("Step")
    axes[0].set_ylabel("Rolling accuracy, 10k (%)")
    handles = [plt.Line2D([], [], color=INK2, ls=(0, (4, 2))), plt.Line2D([], [], color=INK2, ls="-"),
               plt.Line2D([], [], color=INK2, ls=NOSCHED_DASH, lw=1.6)]
    fig.legend(handles, ["original (SGD)", "++ (full)", "++ without LR schedule"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.1))
    out.fig(fig, "fig3_drift_rolling_accuracy")


def tab_pp_nosched(res: Results, out: Out) -> None:
    """Original vs ++ vs ++ without the LR schedule (exp2b + leave-one-out)."""
    need(res, *NOSCHED.values())
    rows, data = [], {}
    for a, (orig, pp) in PP_SOURCES.items():
        ns = NOSCHED[a]
        for setting, key in [("", "stationary"), ("_drift", "drift")]:
            if not all(res.has(e, r + setting) for e, r in (orig, pp, ns)):
                continue
            acc = {t: res.summary(e, r + setting, "final_accuracy") for t, (e, r) in
                   (("o", orig), ("p", pp), ("n", ns))}
            reg = {t: res.summary(e, r + setting, "regret_oracle93") for t, (e, r) in
                   (("o", orig), ("p", pp), ("n", ns))}
            common = sorted(set(reg["o"]) & set(reg["n"]))
            dreg = [100 * (reg["n"][s] - reg["o"][s]) / reg["o"][s] for s in common]
            wins = sum(reg["n"][s] < reg["o"][s] for s in common)
            wins_pp = sum(reg["n"][s] < reg["p"][s] for s in sorted(set(reg["p"]) & set(reg["n"])))
            rows.append([LABEL[a] if not setting else "", key, pm(acc["o"].values(), 100), pm(acc["p"].values(), 100),
                         pm(acc["n"].values(), 100), pm(dreg, 1, 1, signed=True), f"{wins}/{len(common)}"])
            data[f"{a}_{key}"] = {"acc_orig": mstd(acc["o"].values())[0], "acc_pp": mstd(acc["p"].values())[0],
                                  "acc_nosched": mstd(acc["n"].values())[0], "dreg_pct_vs_orig": mstd(dreg)[0],
                                  "regret_wins_vs_orig": wins, "regret_wins_vs_pp": wins_pp}
            out.macro(macro_name("accNoSched", a, key), 100 * mstd(acc["n"].values())[0])
            out.macro(macro_name("dAccNoSched", a, key), 100 * mstd(paired(acc["o"], acc["n"]))[0], "{:+.1f}")
            out.macro(macro_name("dRegretNoSched", a, key), mstd(dreg)[0], "{:+.1f}")
            out.macro(macro_name("winsNoSched", a, key), f"{wins}/{len(common)}")
            out.macro(macro_name("winsNoSchedVsPP", a, key), f"{wins_pp}/{len(common)}")
    if not rows:
        raise MissingResults("no complete original/++/no-schedule triple")
    midrules = tuple(i for i in range(2, len(rows), 2))
    out.table("tab_pp_no_schedule", tabular("llrrrrr", ["", "Setting", "Orig.", "++", "++ no sched.",
                                                        "$\\Delta$reg (\\%)", "Wins"], rows, midrules=midrules))
    out.summary["pp_no_schedule"] = data


def recovery_stats(res: Results, exp: str, run: str, window: int, tol: float) -> dict:
    per_seed, recovered, total = [], 0, 0
    for rec in res.runs(exp, run):
        rt = np.array(recovery_times(res.rewards(rec), drift_steps_of(rec), window, tol), dtype=float)
        total += len(rt)
        recovered += int(np.isfinite(rt).sum())
        if np.isfinite(rt).any():
            per_seed.append(np.nanmean(rt))
    return {"per_seed_mean": per_seed, "recovered": recovered, "total": total}


def tab_recovery(res: Results, out: Out, window: int, tol: float) -> None:
    """Experiment 6: steps until rolling accuracy is back within tol of its pre-drift level."""
    groups = [
        ("Reproduction", [(E1, a, LABEL[a]) for a in REPRO]),
        ("Original vs ++", [(E2, "nb1", "NB1"), (E2, "nb1pp", "NB1++"), (E2, "nb2pp", "NB2++"),
                            (E2, "nb3pp", "NB3++")]),
        ("++ without LR schedule", [(E3, "minus_schedule", "NB1++ no sched."),
                                    (E2B, "nb2pp_nosched", "NB2++ no sched."),
                                    (E2B, "nb3pp_nosched", "NB3++ no sched.")]),
        ("Leave-one-out (NB1++)", [(E3, r, r.replace("minus_", "$-$").replace("_", " ")) for r in LOO]),
        ("Best single (H3)", [(E5B, "best_single_nb1pp", "best NB1++")]),
    ]
    rows, midrules, data = [], [], {}
    for gname, items in groups:
        present = [(e, r, lbl) for e, r, lbl in items if res.has(e, r + "_drift")]
        if not present:
            continue
        midrules.append(len(rows))
        rows.append([f"\\textit{{{gname}}}", "", ""])
        for e, r, lbl in present:
            st = recovery_stats(res, e, r + "_drift", window, tol)
            rows.append([lbl, pm(st["per_seed_mean"], 1e-3, 0), f"{st['recovered']}/{st['total']}"])
            data[f"{e}/{r}"] = {"mean_k": mstd(st["per_seed_mean"])[0] / 1e3, **{k: st[k] for k in ("recovered", "total")}}
            out.macro(macro_name("recovery", e.split("_")[0], r), mstd(st["per_seed_mean"])[0] / 1e3, "{:.0f}")
            out.macro(macro_name("recovered", e.split("_")[0], r), f"{st['recovered']}/{st['total']}")
    if not rows:
        raise MissingResults("no *_drift runs")
    body = tabular("lrr", ["Algorithm", "Recovery (k steps)", "Recovered"], rows, midrules=tuple(midrules[1:]))
    out.table("tab_drift_recovery", body)
    out.summary["drift_recovery"] = {"window": window, "tol": tol, **data}


LOO = ["minus_adamw", "minus_weight_decay", "minus_schedule", "minus_layernorm", "minus_dropout", "minus_gelu"]
LOO_LABEL = {"minus_adamw": "SGD instead of AdamW", "minus_weight_decay": "no weight decay",
             "minus_schedule": "no LR schedule", "minus_layernorm": "no LayerNorm", "minus_dropout": "no dropout",
             "minus_gelu": "sigmoid instead of GELU"}


def loo_deltas(res: Results, setting: str) -> dict:
    full = res.summary(E2, "nb1pp" + setting, "final_accuracy")
    return {r: paired(full, res.summary(E3, r + setting, "final_accuracy"))
            for r in LOO if res.has(E3, r + setting)}


def tab_loo(res: Results, out: Out) -> None:
    need(res, (E2, "nb1pp"), *[(E3, r) for r in LOO])
    full_s = res.summary(E2, "nb1pp", "final_accuracy")
    full_d = res.summary(E2, "nb1pp_drift", "final_accuracy") if res.has(E2, "nb1pp_drift") else {}
    rows = [["Full NB1++", pm(full_s.values(), 100), "", pm(full_d.values(), 100) if full_d else "--", ""]]
    ds, dd = loo_deltas(res, ""), loo_deltas(res, "_drift")
    for r in LOO:
        acc_s = res.summary(E3, r, "final_accuracy")
        acc_d = res.summary(E3, r + "_drift", "final_accuracy") if res.has(E3, r + "_drift") else {}
        rows.append([LOO_LABEL[r], pm(acc_s.values(), 100), pm(ds.get(r, []), 100, 1, signed=True),
                     pm(acc_d.values(), 100) if acc_d else "--", pm(dd.get(r, []), 100, 1, signed=True)])
        out.macro(macro_name("dAccLoo", r, "stationary"), 100 * mstd(ds.get(r, []))[0], "{:+.1f}")
        out.macro(macro_name("dAccLoo", r, "drift"), 100 * mstd(dd.get(r, []))[0], "{:+.1f}")
    pre = (" & \\multicolumn{2}{c}{Stationary} & \\multicolumn{2}{c}{Drift} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    out.table("tab_leave_one_out", tabular("lrrrr", ["Variant", "Acc. (\\%)", "$\\Delta$ vs full", "Acc. (\\%)",
                                                     "$\\Delta$ vs full"], rows, midrules=(1,), pre_header=pre))
    out.summary["leave_one_out"] = {"stationary": {r: mstd(v)[0] for r, v in ds.items()},
                                    "drift": {r: mstd(v)[0] for r, v in dd.items()}}


def fig_loo(res: Results, out: Out) -> None:
    need(res, (E2, "nb1pp"), *[(E3, r) for r in LOO])
    ds, dd = loo_deltas(res, ""), loo_deltas(res, "_drift")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    y = np.arange(len(LOO))[::-1]
    for deltas, off, marker, lbl in [(ds, 0.14, "o", "stationary"), (dd, -0.14, "s", "drift")]:
        if not deltas:
            continue
        ms = [mstd(deltas.get(r, []))for r in LOO]
        ax.errorbar([100 * m for m, _, _ in ms], y + off, xerr=[100 * s for _, s, _ in ms], fmt=marker,
                    color=INK, ms=4.5, mfc="white" if marker == "s" else INK, mew=1.0, elinewidth=0.8,
                    capsize=0, label=lbl)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(y, [LOO_LABEL[r] for r in LOO])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in final accuracy vs. full NB1++ (points)")
    ax.legend(loc="lower right")
    out.fig(fig, "fig4_leave_one_out")


IW_CELLS = {  # row -> {mode: (exp, run)}
    "NB1 (SGD)": {"true": (E4, "nb1_iw_true"), "false": (E2, "nb1"), "clipped": (E4, "nb1_iw_clipped")},
    "NB1++": {"true": (E4, "nb1pp_iw_true"), "false": (E4, "nb1pp_iw_false"), "clipped": (E2, "nb1pp")},
    "NB2 (SGD)": {"true": (E4, "nb2_iw_true"), "false": (E1, "nb2"), "clipped": (E4, "nb2_iw_clipped")},
    "NB2++": {"true": (E4, "nb2pp_iw_true"), "false": (E4, "nb2pp_iw_false"), "clipped": (E2, "nb2pp")},
    "NB2++, mixture prob.": {"clipped": (E4, "nb2pp_iw_clipped_mixture")},
}


def tab_iw(res: Results, out: Out) -> None:
    need(res, (E4, "nb1_iw_true"))
    rows, data = [], {}
    for row, cells in IW_CELLS.items():
        r = [row]
        for mode in ("true", "false", "clipped"):
            if mode in cells and res.has(*cells[mode]):
                acc = res.summary(*cells[mode], "final_accuracy")
                r.append(pm(acc.values(), 100))
                data[f"{row}|{mode}"] = mstd(acc.values())[0]
                key = row.split(",")[0].replace("+", "pp").replace("(SGD)", "") + ("mixture" if "mixture" in row else "")
                out.macro(macro_name("accIw", key, mode),
                          100 * mstd(acc.values())[0])
            else:
                r.append("--")
        rows.append(r)
    out.table("tab_importance_weighting",
              tabular("lrrr", ["Model", "$1/P$ (paper)", "none", "clipped at 10"], rows, midrules=(4,)))
    out.summary["importance_weighting"] = data


def fig_exp5_grid(res: Results, out: Out) -> None:
    runs = sorted(p.name for p in (res.root / E5).glob("nb1pp_c*") if p.is_dir() and not p.name.endswith("_drift"))
    if not runs:
        raise MissingResults(E5)
    cells = {}
    for r in runs:
        m = re.match(r"nb1pp_c(\d+)_lr([\d.e-]+)", r)
        cells[(int(m.group(1)), float(m.group(2)))] = mstd(res.summary(E5, r, "final_accuracy").values())
    Cs = sorted({c for c, _ in cells})
    lrs = sorted({l for _, l in cells})
    grid = np.full((len(Cs), len(lrs)), np.nan)
    for (c, l), (m, _, _) in cells.items():
        grid[Cs.index(c), lrs.index(l)] = 100 * m
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(COL_W * 0.8, 1.9))
    im = ax.imshow(grid, cmap=cmap, aspect="auto")
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    for i in range(len(Cs)):
        for j in range(len(lrs)):
            v = grid[i, j]
            if np.isfinite(v):
                dark = (v - lo) / max(hi - lo, 1e-9) > 0.55
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK, fontweight="bold" if v == hi else "normal")
    ax.set_xticks(range(len(lrs)), [f"{l:g}" for l in lrs])
    ax.set_yticks(range(len(Cs)), [str(c) for c in Cs])
    ax.set_xlabel("Adam learning rate")
    ax.set_ylabel("Hidden units C")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, color=INK2)
    cb.set_label("Final accuracy (%)", fontsize=6.5)
    out.fig(fig, "fig5_single_model_grid")
    best = max(cells, key=lambda k: cells[k][0])
    out.summary["single_model_grid"] = {f"C{c}_lr{l:g}": v[0] for (c, l), v in cells.items()}
    out.macro("bestSingleC", str(best[0]))
    out.macro("bestSingleLr", f"{best[1]:g}")


def tab_h3(res: Results, out: Out) -> None:
    need(res, (E5B, "best_single_nb1pp"))
    items = [("Best single NB1++", E5B, "best_single_nb1pp"), ("NB2++ (15 models)", E2, "nb2pp"),
             ("NB3++ (15 models)", E2, "nb3pp"),
             ("NB1++ no sched. (C=25)", E3, "minus_schedule"), ("NB2++ no sched.", E2B, "nb2pp_nosched"),
             ("NB3++ no sched.", E2B, "nb3pp_nosched"),
             ("NB2 (original)", E1, "nb2"), ("NB3 (original)", E1, "nb3")]
    rows, data = [], {}
    for lbl, e, r in items:
        row = [lbl]
        for setting in ("", "_drift"):
            if res.has(e, r + setting):
                acc = res.summary(e, r + setting, "final_accuracy")
                reg = res.summary(e, r + setting, "regret_oracle93")
                row += [pm(acc.values(), 100), pm(reg.values(), 1e-3, 0)]
                data[f"{r}{setting}"] = mstd(acc.values())[0]
            else:
                row += ["--", "--"]
        rows.append(row)
    best_s = res.summary(E5B, "best_single_nb1pp", "final_accuracy")
    for e, r, nm in [(E2, "nb2pp", "NBtwoPP"), (E2, "nb3pp", "NBthreePP")]:
        if res.has(e, r):
            out.macro(f"dAccBestSingleVs{nm}", 100 * mstd(paired(res.summary(e, r, "final_accuracy"), best_s))[0],
                      "{:+.1f}")
    pre = (" & \\multicolumn{2}{c}{Stationary} & \\multicolumn{2}{c}{Drift} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    if res.has(E3, "minus_schedule"):
        single_ns = {st: res.summary(E3, "minus_schedule" + st, "final_accuracy") for st in ("", "_drift")}
        for r, nm in [("nb2pp_nosched", "NBtwoPPNoSched"), ("nb3pp_nosched", "NBthreePPNoSched")]:
            for st, key in [("", "Stationary"), ("_drift", "Drift")]:
                if res.has(E2B, r + st) and res.has(E3, "minus_schedule" + st):
                    out.macro(f"dAccSingleNoSchedVs{nm}{key}",
                              100 * mstd(paired(res.summary(E2B, r + st, "final_accuracy"), single_ns[st]))[0],
                              "{:+.1f}")
    out.table("tab_single_vs_committee", tabular("lrrrr", ["Model", "Acc. (\\%)", "Regret (k)", "Acc. (\\%)",
                                                           "Regret (k)"], rows, midrules=(3, 6), pre_header=pre))
    out.summary["single_vs_committee"] = data


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def tab_nb3_exp3(res: Results, out: Out, tail: int = 500_000) -> None:
    """The NB3 finding: per-arm EXP3 weight tracks true-positive rate, not model quality."""
    need(res, (E1, "nb3"))
    recs = res.runs(E1, "nb3")
    params = recs[0]["config"]["params"]
    hs, lrs = model_grid(params["hidden"], params["lr"])
    names = [f"C={c}, $\\lambda$={l:g}" for c, l in zip(hs, lrs)]
    K, M = 7, len(hs)
    fav, w_fav, rho_tp, rho_prec, fp_fav, fp_best = ([[] for _ in range(K)] for _ in range(6))
    labels_all = []
    for rec in recs:
        d = rec["_dir"]
        with np.load(d / f"{rec['seed']}.npz") as z:
            if "nb3_played" not in z:
                raise MissingResults("nb3 per-model counts (rerun with current run.py)")
            steps = z["log_steps"]
            i1 = len(steps) - 1
            i0 = int(np.searchsorted(steps, steps[-1] - tail))
            cnt = {k: z[f"nb3_{k}"][i1] - (z[f"nb3_{k}"][i0] if steps[-1] - tail > 0 else 0)
                   for k in ("sampled", "played", "correct")}
            labels_all.append(z["labels"])
        w = pd.read_csv(d / f"{rec['seed']}.csv").filter(like="exp3_w_").iloc[-1].to_numpy().reshape(K, M)
        tp = cnt["correct"] / np.maximum(cnt["sampled"], 1)
        prec = cnt["correct"] / np.maximum(cnt["played"], 1)
        fpr = (cnt["played"] - cnt["correct"]) / np.maximum(cnt["sampled"], 1)
        for k in range(K):
            f = int(w[k].argmax())
            fav[k].append(f)
            w_fav[k].append(w[k, f])
            rho_tp[k].append(spearman(w[k], tp[k]))
            rho_prec[k].append(spearman(w[k], prec[k]))
            fp_fav[k].append(fpr[k, f])
    freq = np.bincount(np.concatenate(labels_all), minlength=K) / sum(len(x) for x in labels_all)
    rows = []
    for k in range(K):
        mode = int(np.bincount(fav[k], minlength=M).argmax())
        share = np.mean(np.array(fav[k]) == mode)
        rows.append([str(k + 1), f"{100 * freq[k]:.1f}", f"{names[mode]} ({share * len(recs):.0f}/{len(recs)})",
                     pm(w_fav[k], 1, 2), pm(rho_tp[k], 1, 2, signed=True), pm(rho_prec[k], 1, 2, signed=True)])
    out.table("tab_nb3_exp3", tabular("rrlrrr", ["Arm", "Freq. (\\%)", "EXP3 favourite (seeds)", "Weight",
                                                 "$\\rho$(w, TP rate)", "$\\rho$(w, precision)"], rows))
    out.macro("nbthreeRhoTpArmsOneTwo", float(np.nanmean([np.nanmean(rho_tp[k]) for k in (0, 1)])), "{:+.2f}")
    out.macro("nbthreeRhoPrecArmsOneTwo", float(np.nanmean([np.nanmean(rho_prec[k]) for k in (0, 1)])), "{:+.2f}")
    out.summary["nb3_exp3"] = {"rho_tp": [float(np.nanmean(v)) for v in rho_tp],
                               "rho_prec": [float(np.nanmean(v)) for v in rho_prec]}


SECTIONS = [fig_reproduction, tab_reproduction, fig_pp, tab_pp, fig_drift_rolling, tab_pp_nosched, tab_loo, fig_loo, tab_iw,
            fig_exp5_grid, tab_h3, tab_nb3_exp3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--figures", default=str(ROOT / "figures"))
    p.add_argument("--tables", default=str(ROOT / "tables"))
    p.add_argument("--recovery-window", type=int, default=10_000)
    p.add_argument("--recovery-tol", type=float, default=0.02)
    a = p.parse_args()
    res = Results(Path(a.results))
    out = Out(Path(a.figures), Path(a.tables))
    skipped = []
    for fn in SECTIONS:
        try:
            fn(res, out)
        except MissingResults as e:
            skipped.append(f"{fn.__name__}: missing {e}")
    try:
        tab_recovery(res, out, a.recovery_window, a.recovery_tol)
    except MissingResults as e:
        skipped.append(f"tab_recovery: missing {e}")
    out.write_meta()
    print(f"Wrote {len(out.made)} outputs + tables/macros.tex ({len(out.macros)} macros), tables/summary.json:")
    for m in out.made:
        print("  " + m)
    for s in skipped:
        print("  skipped " + s)


if __name__ == "__main__":
    main()

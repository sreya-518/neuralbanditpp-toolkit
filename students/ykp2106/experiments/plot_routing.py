"""Figures 2-4 of the routing study (RouterBench replay): accuracy-vs-cost Pareto, topic-shift curves, ablations.

Reads only results/ (summary JSONs and, for Fig. 3, the per-run arrays of the shift stream).

    python experiments/plot_routing.py [--smoke]

Outputs figures/fig2_pareto, fig3_shift, fig4_ablations (.png + .pdf); smoke outputs go under results/smoke*/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.plot_style import (AXIS, BLUE, INK, METHOD_STYLE, MUTED, apply_rc, save,  # noqa: E402
                                    style_axes)
from src.results_io import load_arrays  # noqa: E402
from src.routing_metrics import rolling_accuracy  # noqa: E402

ROUTERS = ("ca_nb2", "ca_nb3", "ca_linucb", "ca_lints")
Q_KEYS = ("b0.25", "b0.50", "b0.75")
FIG_WIDTH = 7.0  # inches: full text width of a 2-column ACM page
STEP = 100  # plot every 100th step
ROLL_WINDOW = 1000
# Fig. 4: variant key -> (label, entity whose color it takes)
ABLATION_ROWS = (("eta_small", "step size η = 0.001", "ca_nb2"), ("eta_large", "step size η = 0.1", "ca_nb2"),
                 ("single_nb1", "single NB model (NB1)", "ca_nb2"), ("committee_nb3", "per-arm committees (NB3)", "ca_nb3"),
                 ("cat_only", "category features only", "ca_nb2"), ("gamma_0.05", "exploration γ = 0.05", "ca_nb2"),
                 ("exp3_correctness", "EXP3 reward: correctness", "ca_nb2"))


# ---------------------------------------------------------------------------------------------- completeness
def _walk_seeds(node, path: str, out: list[tuple[str, int]]) -> None:
    if isinstance(node, dict):
        if isinstance(node.get("seeds"), int):
            out.append((path, node["seeds"]))
        for k, v in node.items():
            if k != "seeds":
                _walk_seeds(v, f"{path}/{k}" if path else str(k), out)
    elif isinstance(node, list):
        for v in node:
            name = v.get("variant", "?") if isinstance(v, dict) else "?"
            _walk_seeds(v, f"{path}/{name}" if path else name, out)


def check_complete(summary: dict, expected_seeds: int) -> list[str]:
    """Warnings (empty = complete): missing runs, smoke results, or any row with fewer seeds than expected."""
    warns = []
    if summary.get("missing"):
        warns.append(f"{len(summary['missing'])} run(s) missing, e.g. {summary['missing'][0]}")
    if summary.get("smoke"):
        warns.append("these are smoke results, not the full study")
    found: list[tuple[str, int]] = []
    _walk_seeds({k: v for k, v in summary.items() if k in ("tables", "ablation_rows", "shift_tables")}, "", found)
    for path, n in found:
        if n < expected_seeds:
            warns.append(f"{path}: {n}/{expected_seeds} seeds")
    return warns


# ---------------------------------------------------------------------------------------------- Fig. 2
def _pt(row: dict) -> tuple[float, float, float, float]:
    return (row["mean_cost"]["mean"], row["accuracy_pct"]["mean"], row["mean_cost"]["ci"], row["accuracy_pct"]["ci"])


def _marker(ax, key: str, row: dict, hollow: bool = False, ms: float = 5.0, label_kw: dict | None = None):
    st = METHOD_STYLE[key]
    x, y, ex, ey = _pt(row)
    kw = dict(mfc="white" if hollow else st["color"], mec=st["color"], mew=1.2)
    if st["marker"] == "x":
        kw = dict(mfc=st["color"], mec=st["color"], mew=1.4)
    ms = ms + (3 if key == "oracle" else 0) - (1.5 if key == "always_mid" else 0) + (1 if hollow else 0)
    ax.errorbar([x], [y], xerr=[ex], yerr=[ey], fmt=st["marker"], color=st["color"], ms=ms,
                elinewidth=0.8, capsize=1.5, zorder=5 if hollow else 4, **kw)
    return x, y


def _spread(ys: list[float], gap: float) -> list[float]:
    """Push descending label positions apart by at least `gap` (data units), keeping order."""
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i - 1] - gap)
    return out


def _label(ax, text: str, xy, off, color=INK, ha="left", va="center", **kw):
    ax.annotate(text, xy=xy, xytext=off, textcoords="offset points", fontsize=7, color=color, ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=3) if kw.pop("arrow", False) else None,
                **kw)


def plot_pareto(summary: dict, out_base: Path) -> list[Path]:
    """Fig. 2: accuracy (%) vs mean normalized cost; (a) all methods, (b) zoom on the routers vs the mix line."""
    apply_rc()
    tab = summary["tables"]["iid"]
    mid = tab["b0.50"]["rows"]  # budget-free methods are identical at every q; read them from one table
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    mx = [_pt(mid[k])[:2] for k in ("always_mid", "always_exp")]
    mix_x, mix_y = zip(*mx)
    lines = {k: sorted(((tab[q]["rows"][k], tab[q]["q"]) for q in tab), key=lambda t: t[1]) for k in ROUTERS if
             all(k in tab[q]["rows"] for q in tab)}
    for ax in (a, b):
        style_axes(ax, "both")
        ax.plot(mix_x, mix_y, color=METHOD_STYLE["mix"]["color"], ls=METHOD_STYLE["mix"]["ls"], lw=1.2, zorder=2)
        for k, pts in lines.items():
            st = METHOD_STYLE[k]
            xs, ys = [_pt(r)[0] for r, _ in pts], [_pt(r)[1] for r, _ in pts]
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.6, zorder=3)
            for r, _ in pts:
                _marker(ax, k, r, ms=4.5)
    # (a) static references, learners without a budget, fixed-lambda points, Oracle
    refs = {"always_cheap": None, "always_mid": ((8, -14), "left"), "always_exp": ((0, 8), "center"),
            "random": ((7, 0), "left"), "oracle": ((7, 2), "left"), "nb2": ((6, -7), "left"), "nb3": ((0, -15), "center")}
    for k, spec in refs.items():
        if k not in mid:
            continue
        pos = _marker(a, k, mid[k])
        if spec is not None:
            _label(a, METHOD_STYLE[k]["label"], pos, spec[0], ha=spec[1])
    for k in ("ca_nb2_fixed_0.25", "ca_nb2_fixed_0.5", "ca_nb2_fixed_1.0"):
        if k in mid:
            _marker(a, k, mid[k], hollow=True, ms=5.5)  # drawn above the (smaller) Always-GPT-3.5 diamond
    if "ca_nb2_fixed_0.25" in mid:
        _label(a, "fixed \u03bb = 0.25", _pt(mid["ca_nb2_fixed_0.25"])[:2], (-6, 4), color=BLUE, ha="right")
    if "ca_nb2_fixed_0.5" in mid:
        _label(a, "fixed \u03bb = 0.5, 1", _pt(mid["ca_nb2_fixed_0.5"])[:2], (18, -3), color=BLUE, ha="left", arrow=True)
    mxy = (0.15, mix_y[0] + (0.15 - mix_x[0]) * (mix_y[1] - mix_y[0]) / (mix_x[1] - mix_x[0]))
    _label(a, "mix line", mxy, (-3, 9), color=METHOD_STYLE["mix"]["color"], ha="right")
    # router bundle: one label in (a); individual labels with leader lines in (b)
    top = [_pt(pts[-1][0])[:2] for pts in lines.values()]
    if "ca_linucb" in lines:
        _label(a, "budget routers (zoom in b)", _pt(lines["ca_linucb"][1][0])[:2], (-8, 22), ha="right", arrow=True)
    ends = sorted(((y, k) for (x, y), k in zip(top, lines)), reverse=True)
    ys = _spread([y for y, _ in ends], 1.7)
    for (y0, k), y1 in zip(ends, ys):
        x0 = _pt(lines[k][-1][0])[0]
        b.annotate(METHOD_STYLE[k]["label"], xy=(x0, y0), xytext=(0.88, y1 - 1.8), textcoords="data", fontsize=7,
                   color=INK, ha="left", va="center",
                   arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.7, shrinkA=1, shrinkB=3))
    a.set_xlim(-0.02, 1.12)
    a.set_ylim(58, 95)
    if "always_cheap" in mid:
        c0, a0 = _pt(mid["always_cheap"])[:2]
        a.text(0.02, 59.2, f"Always Mistral-7B: {a0:.1f}% at cost {c0:.2f} (off scale)", fontsize=6.5, color=MUTED)
    b.set_xlim(0.2, 1.03)
    for ax, t in ((a, "(a) All methods"), (b, "(b) Routers vs. the mix line")):
        ax.set_title(t, loc="left", fontsize=8, color=INK)
        ax.set_xlabel("Mean cost (fraction of always-GPT-4)")
    a.set_ylabel("Accuracy (%)")
    for i, (_, qv) in enumerate(next(iter(lines.values()))):
        at_q = [_pt(pts[i][0]) for pts in lines.values()]
        b.text(at_q[0][0], max(p[1] for p in at_q) + 1.0, f"q={qv:g}", fontsize=6.5, color=MUTED, ha="center", va="bottom")
    fig.tight_layout()
    return save(fig, out_base)


# ---------------------------------------------------------------------------------------------- Fig. 3
def _band(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seed mean and 95% CI half-width of a (seeds, points) array."""
    n = curves.shape[0]
    mean = curves.mean(axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    return mean, stats.t.ppf(0.975, n - 1) * curves.std(axis=0, ddof=1) / np.sqrt(n)


def _load_shift(runs_dir: Path, method: str, label: str, seeds) -> list[tuple[dict, dict]]:
    base = Path(runs_dir) / "shift" / method / label
    return [load_arrays(base / f"seed_{s}.npz", base / f"seed_{s}.json") for s in seeds]


def plot_shift(runs_dir: Path, cfg: dict, out_base: Path) -> list[Path]:
    """Fig. 3: shift stream. (a) rolling accuracy at q=0.5; (b) cumulative spend vs budget-to-date for ca_nb2.

    runs_dir holds shift/<method>/<b0.XX>/seed_<n>.{npz,json}; cfg has "seeds" and optionally "smoke"/"mid".
    """
    apply_rc()
    seeds = cfg["seeds"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.9))
    runs50 = {m: _load_shift(runs_dir, m, "b0.50", seeds) for m in ("ca_nb2", "ca_linucb")}
    n = len(runs50["ca_nb2"][0][0]["correct"])
    steps = np.arange(STEP, n + 1, STEP)
    idx = steps - 1
    curves = {
        "ca_nb2": np.stack([rolling_accuracy(r[0]["correct"], ROLL_WINDOW)[idx] for r in runs50["ca_nb2"]]) * 100,
        "ca_linucb": np.stack([rolling_accuracy(r[0]["correct"], ROLL_WINDOW)[idx] for r in runs50["ca_linucb"]]) * 100,
        "oracle": np.stack([rolling_accuracy(r[0]["oracle_correct"], ROLL_WINDOW)[idx] for r in runs50["ca_nb2"]]) * 100,
    }
    ends = []
    for k in ("oracle", "ca_linucb", "ca_nb2"):
        mean, half = _band(curves[k])
        st = METHOD_STYLE[k]
        a.fill_between(steps, mean - half, mean + half, color=st["color"], alpha=0.18, lw=0)
        a.plot(steps, mean, color=st["color"], ls=st["ls"], lw=1.5)
        ends.append((k, float(mean[-1])))
    # midpoint: from the summary when it records one; otherwise the stream midpoint n // 2 (the summarizer uses stream.n // 2)
    mid = None if cfg.get("smoke") else cfg.get("mid") or n // 2
    for ax in (a, b):
        style_axes(ax, "y")
        ax.set_xlim(0, n * 1.0)
        ax.set_xlabel("Step")
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
        if mid is not None:
            ax.axvline(mid, color=AXIS, lw=0.9, ls=(0, (2, 2)), zorder=0)
    ylo = min(c.mean(0).min() for c in curves.values())
    a.set_ylim(max(0, ylo - 6), 100)
    ypos = {"oracle": 0, "ca_linucb": 6, "ca_nb2": -6}
    for k, y in ends:
        a.annotate(METHOD_STYLE[k]["label"], xy=(n, y), xytext=(3, ypos[k]), textcoords="offset points", fontsize=7.5,
                   color=INK, ha="left", va="center", annotation_clip=False)
    if mid is not None:
        a.text(mid, a.get_ylim()[0] + 1, " topic shift", fontsize=7, color=MUTED, ha="left", va="bottom")
    a.set_ylabel(f"Rolling accuracy (%, window {ROLL_WINDOW:,})")
    a.set_title("(a) Accuracy at q = 0.5", loc="left", fontsize=8, color=INK)
    # (b) cumulative spend as % of the budget-to-date (100% = on pace), ca_nb2 at each q; from step 2,000 on (earlier steps swing far outside the range)
    st = METHOD_STYLE["ca_nb2"]
    keep = steps >= 2000
    lab_y = {0.25: 105.0, 0.5: 100.0, 0.75: 95.0}
    for (label, ls), q in zip((("b0.25", "-"), ("b0.50", (0, (5, 2))), ("b0.75", (0, (1, 1.5)))), (0.25, 0.5, 0.75)):
        runs = _load_shift(runs_dir, "ca_nb2", label, seeds)
        cum = np.stack([100 * np.cumsum(r[0]["cost_norm"])[idx] / (r[1]["B"] * steps) for r in runs])[:, keep]
        mean, half = _band(cum)
        b.fill_between(steps[keep], mean - half, mean + half, color=st["color"], alpha=0.15, lw=0)
        b.plot(steps[keep], mean, color=st["color"], ls=ls, lw=1.5)
        # margin key: a short sample of the line style next to its label (the three curves end together)
        b.plot([n * 1.04, n * 1.12], [lab_y[q]] * 2, color=st["color"], ls=ls, lw=1.5, clip_on=False)
        b.text(n * 1.14, lab_y[q], f"q = {q:g}", fontsize=7.5, color=INK, ha="left", va="center")
    b.axhline(100, color=INK, lw=0.9, zorder=1)
    b.set_ylim(75, 115)
    b.set_ylabel("Cumulative spend (% of budget-to-date)")
    b.set_title("(b) CA-NB2 spend vs. budget (100% = on pace)", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    return save(fig, out_base)


# ---------------------------------------------------------------------------------------------- Fig. 4
def plot_ablations(abl: dict, out_base: Path) -> list[Path]:
    """Fig. 4: paired change in accuracy vs the default CA-NB2 (95% CI); % of budget printed beside each row."""
    apply_rc()
    byname = {r["variant"].split(" (")[0]: r for r in abl["ablation_rows"]}
    rows = [(lab, ent, byname[key]) for key, lab, ent in ABLATION_ROWS if key in byname]
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    style_axes(ax, "x")
    ys = np.arange(len(rows))[::-1]
    for y, (lab, ent, r) in zip(ys, rows):
        c = METHOD_STYLE[ent]["color"]
        d = r["delta_acc"]
        ax.errorbar([d["mean"]], [y], xerr=[d["ci"]], fmt="o", color=c, ms=5, elinewidth=1.3, capsize=2.5, zorder=3)
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    ax.set_yticks(ys, [lab for lab, _, _ in rows], fontsize=7.5)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    lo = min(r["delta_acc"]["mean"] - r["delta_acc"]["ci"] for _, _, r in rows)
    hi = max(r["delta_acc"]["mean"] + r["delta_acc"]["ci"] for _, _, r in rows)
    pad = 0.15 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Δ accuracy vs. default (points)")
    ax.spines["left"].set_visible(False)
    ax.annotate("Budget used (%)", xy=(1.0, 1.0), xycoords="axes fraction", xytext=(16, 3), textcoords="offset points",
                fontsize=6.5, color=MUTED, ha="center", va="bottom", annotation_clip=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ax.tick_params(axis="x", labelsize=7)
    for y, (_, _, r) in zip(ys, rows):
        ax.annotate(f"{r['budget_pct']['mean']:.1f}", xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", fontsize=7.5, color=INK, ha="left", va="center", annotation_clip=False)
    fig.subplots_adjust(left=0.46, right=0.82, bottom=0.2, top=0.88)
    return save(fig, out_base)


# ---------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", type=Path, default=Path("experiments/configs/extension.yaml"))
    ap.add_argument("--ablation-config", type=Path, default=Path("experiments/configs/extension_ablations.yaml"))
    args = ap.parse_args(argv)
    smoke = args.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(args.config.read_text())
    acfg = yaml.safe_load(args.ablation_config.read_text())
    main_dir = Path(cfg["smoke"]["results_dir"] if smoke else cfg.get("results_dir", "results/routing"))
    abl_dir = Path(acfg["smoke"]["results_dir"] if smoke else acfg["results_dir"])
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]
    aseeds = acfg["smoke"]["seeds"] if smoke else acfg["seeds"]
    summary = json.loads((main_dir / "summary.json").read_text())
    abl = json.loads((abl_dir / "summary.json").read_text())
    out_dir = main_dir if smoke else Path("figures")
    warns = [f"[routing] {w}" for w in check_complete(summary, len(seeds))]
    warns += [f"[ablations] {w}" for w in check_complete(abl, len(aseeds))]
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    paths = plot_pareto(summary, out_dir / "fig2_pareto")
    paths += plot_shift(abl_dir, {"seeds": aseeds, "smoke": smoke, "mid": abl.get("shift_mid")}, out_dir / "fig3_shift")
    paths += plot_ablations(abl, out_dir / "fig4_ablations")
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

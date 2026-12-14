"""Routing study summary: per stream and budget, accuracy / cost / % of budget / scalarized regret (PLAN 4.4-4.5).

python experiments/summarize_extension.py --config experiments/configs/extension.yaml [--smoke]
Writes <results_dir>/summary.md and .json. Missing or stale runs are listed, never crash the report.
Budget-free methods are repeated in every budget table; their % of budget uses that table's B.
With `--config experiments/configs/extension_ablations.yaml` (a config with `main_config`) the report is the
ablation study (task 11): "Ablations (iid, q = 0.5)" and "Controller on/off" tables (default, committee and
fixed-lambda results are read from the main study, not rerun), the shift-stream tables per budget, and the
accuracy / spend before vs after the shift midpoint for ca_nb2, ca_nb3, ca_linucb.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.check_reproduction import summarize_provenance  # noqa: E402
from experiments.launch_extension import (  # noqa: E402
    config_blocks, is_budgeted, load_main_config, plan_routing_runs,
)
from experiments.run_routing import (  # noqa: E402
    RoutingInputs, RoutingSpec, budget_label, load_routing_run, routing_run_exists, routing_stale_fields,
)
from src.metrics import mean_ci95  # noqa: E402
from src.results_io import git_info  # noqa: E402
from src.routing_metrics import (  # noqa: E402
    accuracy, lam_at_cap_pct, mean_cost, rolling_accuracy, scalarized_regret,
)

LAM_EVAL = 1.0  # EXTENSION X19
REGRET_CAVEAT = (f"Caveat (EXTENSION X19): scalarized regret with λ_eval = {LAM_EVAL:g} weighs cost at full value, so it "
                 "rewards spending less (`always_mid` has the lowest regret); rank methods by accuracy at a matched % of "
                 "budget instead. % of budget for budget-free rows and for the Oracle is a cost reference only.")
SHIFT_WINDOW = 10_000  # steps before / after the shift midpoint (task 11)
SHIFT_ROLL = 1_000     # rolling-accuracy window
SHIFT_METHODS = ("ca_nb2", "ca_nb3", "ca_linucb")


def shift_window_stats(correct: np.ndarray, cost_norm: np.ndarray, mid: int, window: int = SHIFT_WINDOW,
                       roll: int = SHIFT_ROLL) -> dict | None:
    """Accuracy before [mid-window, mid) and after [mid, mid+window) the shift, mean normalized cost in
    the two windows and in the two halves [0, mid), [mid, n), and the rolling accuracy (trailing `roll`
    steps) at its lowest and at its last point of the post window. None if the run ends before `mid`."""
    c = np.asarray(correct, dtype=np.float64)
    k = np.asarray(cost_norm, dtype=np.float64)
    n = len(c)
    if n <= mid or mid <= 0:
        return None
    pre, post = slice(max(0, mid - window), mid), slice(mid, min(n, mid + window))
    r = rolling_accuracy(c, roll)[post]
    return {"acc_pre": float(c[pre].mean()), "acc_post": float(c[post].mean()),
            "cost_pre": float(k[pre].mean()), "cost_post": float(k[post].mean()),
            "cost_half1": float(k[:mid].mean()), "cost_half2": float(k[mid:].mean()),
            "roll_min_post": float(r.min()), "roll_end_post": float(r[-1])}


def run_stats(arrays: dict, meta: dict, shift_mid: int | None = None) -> dict:
    """Per-run scalars (arrays are dropped after this, so 400+ runs fit in memory). `shift_mid` (the shift
    stream's midpoint step) adds before/after-shift windows for the method and for the Oracle."""
    reg = scalarized_regret(arrays["correct"], arrays["cost_norm"], arrays["oracle_correct"],
                            arrays["oracle_cost_norm"], LAM_EVAL)
    cap = (lam_at_cap_pct(arrays["lam"], meta["lambda_max"])
           if meta.get("controller") == "budget" and meta.get("lambda_max") is not None else None)
    shift = shift_oracle = None
    if shift_mid is not None and meta.get("stream") == "shift":
        shift = shift_window_stats(arrays["correct"], arrays["cost_norm"], shift_mid)
        shift_oracle = shift_window_stats(arrays["oracle_correct"], arrays["oracle_cost_norm"], shift_mid)
    return {"shift": shift, "shift_oracle": shift_oracle,
            "seed": int(meta["seed"]), "accuracy": accuracy(arrays["correct"]),
            "mean_cost": mean_cost(arrays["cost_norm"]), "regret_T": float(reg[-1]) if len(reg) else 0.0,
            "lam_at_cap_pct": cap, "oracle_accuracy": accuracy(arrays["oracle_correct"]),
            "oracle_mean_cost": mean_cost(arrays["oracle_cost_norm"]),
            "order_sha": hashlib.sha256(np.ascontiguousarray(arrays["order"]).tobytes()).hexdigest()[:16]}


def _ci(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "ci": None}
    m, h = mean_ci95(values)
    return {"mean": m, "ci": None if math.isnan(h) else h}


def gain_over_mix(runs: list[dict], mid: list[dict], exp: list[dict]) -> list[float]:
    """Per seed, in accuracy points: accuracy minus the line through (cost, accuracy) of always_mid and
    always_exp evaluated at the run's own mean normalized cost (EXTENSION X19)."""
    lo, hi = {r["seed"]: r for r in mid}, {r["seed"]: r for r in exp}
    out = []
    for r in runs:
        a, b = lo.get(r["seed"]), hi.get(r["seed"])
        if a is None or b is None or b["mean_cost"] == a["mean_cost"]:
            continue
        w = (r["mean_cost"] - a["mean_cost"]) / (b["mean_cost"] - a["mean_cost"])
        out.append(100 * (r["accuracy"] - (a["accuracy"] + w * (b["accuracy"] - a["accuracy"]))))
    return out


def build_tables(stats: dict, methods: list[str], budgeted: set[str], streams: list[str],
                 budgets: list[float], B: dict) -> dict:
    """stats[(stream, method, q or None)] = [run_stats...]; B[(stream, q)] = normalized budget.

    Returns {stream: {"b0.50": {"B": .., "rows": {method|"oracle": {...}}}}} plus an order check (X20).
    """
    out: dict = {}
    order_ok = True
    for stream in streams:
        out[stream] = {}
        for q in budgets:
            b = B[(stream, q)]
            rows: dict = {}
            oracle: dict[int, dict] = {}
            for m in methods:
                runs = stats.get((stream, m, q if m in budgeted else None), [])
                caps = [r["lam_at_cap_pct"] for r in runs if r["lam_at_cap_pct"] is not None]
                rows[m] = {"seeds": len(runs), "accuracy_pct": _ci([100 * r["accuracy"] for r in runs]),
                           "mean_cost": _ci([r["mean_cost"] for r in runs]),
                           "budget_pct": _ci([100 * r["mean_cost"] / b for r in runs]),
                           "regret_T": _ci([r["regret_T"] for r in runs]),
                           "lam_at_cap_pct": float(np.mean(caps)) if caps else None, "gain_pts": None}
                if m in budgeted:
                    g = gain_over_mix(runs, stats.get((stream, "always_mid", None), []),
                                      stats.get((stream, "always_exp", None), []))
                    rows[m]["gain_pts"] = _ci(g) if g else None
                for r in runs:
                    prev = oracle.setdefault(r["seed"], r)
                    order_ok &= prev["order_sha"] == r["order_sha"]
            orc = list(oracle.values())
            rows["oracle"] = {"seeds": len(orc), "accuracy_pct": _ci([100 * r["oracle_accuracy"] for r in orc]),
                              "mean_cost": _ci([r["oracle_mean_cost"] for r in orc]),
                              "budget_pct": _ci([100 * r["oracle_mean_cost"] / b for r in orc]),
                              "regret_T": {"mean": 0.0, "ci": 0.0} if orc else {"mean": None, "ci": None},
                              "lam_at_cap_pct": None, "gain_pts": None}
            out[stream][budget_label(q)] = {"q": q, "B": b, "rows": rows}
    return {"tables": out, "same_order_within_seed": order_ok}


def collect_stats(results_dir: Path, specs: list, inputs: RoutingInputs) -> tuple[dict, list, list]:
    """Per-run stats of every spec found (and not stale) in `results_dir`, missing/stale names, provenance."""
    stats: dict = {}
    missing: list[str] = []
    prov: list[dict] = []
    cache: dict = {}
    mids: dict = {}
    for s in specs:
        key = (s.stream, s.features, s.arms, s.budget_q)
        if key not in cache:
            cache[key] = inputs.budget(s)
        name = f"{s.stream}/{s.method}/{budget_label(s.budget_q)}/seed_{s.seed}"
        if not routing_run_exists(results_dir, s):
            missing.append(name)
            continue
        if (stale := routing_stale_fields(results_dir, s, cache[key])):
            missing.append(f"{name} (stale: {', '.join(stale)})")
            continue
        if s.stream == "shift" and s.stream not in mids:
            mids[s.stream] = inputs.stream(s).n // 2  # the midpoint of the whole stream (not of a short run)
        arrays, meta = load_routing_run(results_dir, s)
        stats.setdefault((s.stream, s.method, s.budget_q), []).append(run_stats(arrays, meta, mids.get(s.stream)))
        prov.append({"commit": str(meta.get("git_commit", "unknown"))[:7], "dirty": bool(meta.get("git_dirty")),
                     "numpy": str(meta.get("numpy", "unknown")), "numba": str(meta.get("numba", "unknown"))})
    return stats, missing, prov


def load_stats(results_dir: Path, cfg: dict, smoke: bool, inputs: RoutingInputs) -> tuple[dict, dict, list, list]:
    """Per-run stats for every matching run on disk, B per (stream, q), missing/stale runs, provenance."""
    _, specs = plan_routing_runs(cfg, smoke)
    stats, missing, prov = collect_stats(results_dir, specs, inputs)
    B: dict = {}
    for blk in config_blocks(cfg):
        for stream in blk["streams"]:
            for q in blk["budgets"]:
                spec = RoutingSpec(stream, "_", "_", 0, float(q), {}, cfg.get("features", "embed+cat"),
                                   arms=tuple(cfg["arms"]))
                B[(stream, float(q))] = inputs.budget(spec)
    return stats, B, missing, prov


def _pm(c: dict, scale: float = 1.0, nd: int = 1) -> str:
    if c["mean"] is None:
        return "missing"
    h = "n/a" if c["ci"] is None else f"{c['ci'] * scale:.{nd}f}"
    return f"{c['mean'] * scale:.{nd}f} ± {h}"


def stream_table_lines(result: dict, expected: int) -> list[str]:
    """Markdown tables per stream and budget (rows: methods + Oracle)."""
    L: list[str] = []
    for stream, tables in result["tables"].items():
        for label, t in tables.items():
            L += [f"## Stream `{stream}`, budget q = {t['q']:.2f} (B = {t['B']:.4f})", "",
                  "| Method | Accuracy % | Mean normalized cost | % of budget | Scalarized regret at T "
                  "(λ_eval = 1) | λ at cap % | Gain over a cost-matched mix (pts) | Seeds |",
                  "|---|---|---|---|---|---|---|---|"]
            for m, r in t["rows"].items():
                cap = "" if r["lam_at_cap_pct"] is None else f"{r['lam_at_cap_pct']:.1f}"
                name = "Oracle" if m == "oracle" else m
                L.append(f"| {name} | {_pm(r['accuracy_pct'], 1, 2)} | {_pm(r['mean_cost'], 1, 4)} | "
                         f"{_pm(r['budget_pct'], 1, 1)} | {_pm(r['regret_T'], 1, 1)} | {cap} | "
                         f"{'' if r['gain_pts'] is None else _signed(r['gain_pts'])} | {r['seeds']}/{expected} |")
            L.append("")
    return L


def render(result: dict, cfg: dict, smoke: bool, expected: int, missing: list[str],
           provenance: dict | None) -> str:
    L = [f"# Routing study summary{' (SMOKE: tiny T, numbers not meaningful)' if smoke else ''}", "",
         f"Arms (cheap → expensive): {', '.join(cfg['arms'])}. Expected {expected} seeds per row. "
         f"Same prompt order for every method within a seed: "
         f"{'yes' if result['same_order_within_seed'] else 'NO (check results)'}.", "",
         "Mean ± 95% CI over seeds. Normalized cost = cost / the most expensive arm's mean cost. "
         "% of budget = 100 · mean normalized cost / B. Scalarized regret vs Oracle at T uses "
         f"λ_eval = {LAM_EVAL:g} (EXTENSION X19). λ at cap % = mean over seeds of the % of steps with "
         "λ ≥ λ_max − 1e-9 (budget-controlled methods only; EXTENSION X18). Gain over a cost-matched mix = accuracy "
         "minus the straight line between `always_mid` and `always_exp` at the method's own mean normalized cost "
         "(per seed; budget-controlled methods only).", REGRET_CAVEAT, ""]
    L += stream_table_lines(result, expected)
    L += [f"Missing or stale runs: {len(missing)}" + (
        f" ({', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''})" if missing else ""), ""]
    if provenance is not None:
        L += ["## Provenance", "", "| Commit | Runs |", "|---|---|"]
        L += [f"| {c} | {n} |" for c, n in sorted(provenance["commits"].items())]
        L += ["", f"Runs: {provenance['n_runs']}; dirty runs: {provenance['dirty_runs']}; "
                  f"numpy: {', '.join(provenance['numpy']) or 'n/a'}; numba: {', '.join(provenance['numba']) or 'n/a'}; "
                  f"current HEAD: {provenance['head']}."]
        for w in provenance["warnings"]:
            L += ["", f"WARNING: {w}"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- ablations and shift (task 11, EXTENSION X22)
def _paired(a: list[dict], b: list[dict], f) -> dict:
    """mean ± CI of f(run_a) - f(run_b) over the seeds both lists have (same prompt order within a seed)."""
    base = {r["seed"]: r for r in b}
    return _ci([f(r) - f(base[r["seed"]]) for r in a if r["seed"] in base])


def build_ablation_table(runs: dict, default: str, B: float) -> list[dict]:
    """Rows in `runs` order: accuracy % ± CI, accuracy and spend deltas vs `default` (paired by seed;
    points of accuracy / points of % of budget), % of budget."""
    ref = runs.get(default, [])
    rows = []
    for name, rs in runs.items():
        rows.append({"variant": name, "seeds": len(rs),
                     "accuracy_pct": _ci([100 * r["accuracy"] for r in rs]),
                     "delta_acc": _paired(rs, ref, lambda r: 100 * r["accuracy"]),
                     "budget_pct": _ci([100 * r["mean_cost"] / B for r in rs]),
                     "delta_spend": _paired(rs, ref, lambda r: 100 * r["mean_cost"] / B)})
    return rows


def match_controller_off(fixed: dict, on: dict, B: dict) -> list[dict]:
    """Pair each fixed-lambda label with the budget-controlled run (`on[q]`) whose mean spend is closest to
    the fixed run's mean spend, so the comparison is at (nearly) equal spend."""
    out = []
    for label, fr in fixed.items():
        row = {"fixed": label, "q": None, "B": None, "seeds": len(fr),
               "fixed_acc": _ci([100 * r["accuracy"] for r in fr]), "fixed_cost": _ci([r["mean_cost"] for r in fr]),
               "on_acc": _ci([]), "on_cost": _ci([]), "delta_acc": None, "spend_gap_pct": None}
        cands = {q: rs for q, rs in on.items() if rs}
        if fr and cands:
            f = float(np.mean([r["mean_cost"] for r in fr]))
            q = min(cands, key=lambda k: (abs(float(np.mean([r["mean_cost"] for r in cands[k]])) - f), k))
            o = cands[q]
            row.update(q=q, B=B.get(q), on_acc=_ci([100 * r["accuracy"] for r in o]),
                       on_cost=_ci([r["mean_cost"] for r in o]))
            row["delta_acc"] = _paired(o, fr, lambda r: 100 * r["accuracy"])  # controlled - fixed, by seed
            row["spend_gap_pct"] = 100 * (row["on_cost"]["mean"] - row["fixed_cost"]["mean"]) / row["fixed_cost"]["mean"]
        out.append(row)
    return out


def _window_row(ws: list[dict], b: float) -> dict:
    return {"seeds": len(ws),
            "acc_pre": _ci([100 * w["acc_pre"] for w in ws]), "acc_post": _ci([100 * w["acc_post"] for w in ws]),
            "change": _ci([100 * (w["acc_post"] - w["acc_pre"]) for w in ws]),
            "roll_min_post": _ci([100 * w["roll_min_post"] for w in ws]),
            "roll_end_post": _ci([100 * w["roll_end_post"] for w in ws]),
            "budget_pre": _ci([100 * w["cost_pre"] / b for w in ws]),
            "budget_post": _ci([100 * w["cost_post"] / b for w in ws]),
            "budget_half1": _ci([100 * w["cost_half1"] / b for w in ws]),
            "budget_half2": _ci([100 * w["cost_half2"] / b for w in ws])}


def build_shift_windows(stats: dict, methods: list[str], budgets: list[float], B: dict, stream: str = "shift") -> dict:
    """{budget label: {"q", "B", "rows": {method|"oracle": {...}}}}: accuracy before / after the midpoint,
    the signed change (after - before), rolling-accuracy dip and end value, and % of budget in each half."""
    out: dict = {}
    for q in budgets:
        b = B[(stream, q)]
        rows: dict = {}
        oracle: dict = {}
        for m in methods:
            runs = [r for r in stats.get((stream, m, q), []) if r.get("shift")]
            for r in runs:
                oracle.setdefault(r["seed"], r["shift_oracle"])
            rows[m] = _window_row([r["shift"] for r in runs], b)
        rows["oracle"] = _window_row(list(oracle.values()), b)
        out[budget_label(q)] = {"q": q, "B": b, "rows": rows}
    return out


def same_order(run_lists) -> bool:
    """True if, for every seed, all runs in all the lists saw the same prompt order (`order_sha`, X9/X20)."""
    seen: dict = {}
    for runs in run_lists:
        for r in runs:
            if seen.setdefault(r["seed"], r["order_sha"]) != r["order_sha"]:
                return False
    return True


def _signed(c: dict | None, nd: int = 2) -> str:
    if c is None or c["mean"] is None:
        return "missing"
    h = "n/a" if c["ci"] is None else f"{c['ci']:.{nd}f}"
    return f"{c['mean']:+.{nd}f} ± {h}"


def _yn(ok) -> str:
    return "n/a" if ok is None else ("yes" if ok else "NO (check results)")


def render_ablations(d: dict, cfg: dict, smoke: bool, missing: list[str]) -> str:
    """Markdown report of the ablation study from `d` (see `ablation_data`)."""
    expected = len(cfg["smoke"]["seeds"] if smoke else cfg["seeds"])
    L = [f"# Routing ablations and shift stream{' (SMOKE: tiny T, numbers not meaningful)' if smoke else ''}", "",
         f"Arms (cheap → expensive): {', '.join(cfg['arms'])}. Expected {expected} seeds per row. Mean ± 95% CI over "
         "seeds; Δ columns are paired by seed (same prompt order within a seed, EXTENSION X9). Default = `ca_nb2` "
         "(budget controller, tuned η); the default, the committee and the fixed-λ (controller off) rows are "
         "read from the main study, not rerun. % of budget = 100 · mean normalized cost / B.", REGRET_CAVEAT, "",
         f"## Ablations (iid, q = 0.5) (B = {d['B_ablation']:.4f})", "",
         f"Same prompt order within a seed (ablation and main-study runs used here): {_yn(d.get('order_ok_iid'))}.", "",
         "| Variant | Accuracy % ± CI | Δ accuracy vs default (pts) | % of budget | Δ spend (pts) | Seeds |",
         "|---|---|---|---|---|---|"]
    for r in build_ablation_table(d["ablation"], d["default"], d["B_ablation"]):
        L.append(f"| {r['variant']} | {_pm(r['accuracy_pct'], 1, 2)} | {_signed(r['delta_acc'])} | "
                 f"{_pm(r['budget_pct'], 1, 1)} | {_signed(r['delta_spend'], 1)} | {r['seeds']}/{expected} |")
    L += ["", "## Controller on/off (closest spend) (iid)", "",
          "Each fixed-λ run (no controller) next to the budget-controlled `ca_nb2` run whose spend is closest. "
          "Fixed-λ runs spend whatever λ implies, so both spends are shown; Δ accuracy = controlled − fixed. "
          "`controller_off_fair` is fixed λ = 0.25 with λ_max = 2, so EXP3 learns at the same speed as under the "
          "controller (EXTENSION X18).",
          "Only rows with a spend gap within ±5% are equal-spend comparisons; rows outside are cost references, "
          "not on/off effects.", "",
          "| Fixed-λ run | Accuracy % | Mean normalized cost | Matched controlled run | Accuracy % | "
          "Mean normalized cost | Δ accuracy (pts) | Spend gap (% of fixed spend) |", "|---|---|---|---|---|---|---|---|"]
    for r in match_controller_off(d["fixed"], d["on"], d["B_main"]):
        match = "missing" if r["q"] is None else f"`ca_nb2`, q = {r['q']:.2f} (B = {r['B']:.4f})"
        da = _signed(r["delta_acc"])
        gap = "missing" if r["spend_gap_pct"] is None else f"{r['spend_gap_pct']:+.1f}"
        L.append(f"| {r['fixed']} | {_pm(r['fixed_acc'], 1, 2)} | {_pm(r['fixed_cost'], 1, 4)} | {match} | "
                 f"{_pm(r['on_acc'], 1, 2)} | {_pm(r['on_cost'], 1, 4)} | {da} | {gap} |")
    L.append("")
    if d.get("shift") is not None:
        L += ["## Shift stream: tables per budget", "",
              "Stream `shift`: the first half is 80% topic group A, the second half the remaining prompts "
              "(EXTENSION X10). B is the budget of the shift stream (EXTENSION X12). "
              f"Same prompt order within a seed: {_yn(d.get('order_ok_shift'))}.", ""]
        L += stream_table_lines(d["shift"], expected)
    if d.get("shift_windows"):
        L += [f"## Shift stream: before vs after the midpoint (±{SHIFT_WINDOW:,} steps)", "",
              f"Accuracy in [mid − {SHIFT_WINDOW:,}, mid) and [mid, mid + {SHIFT_WINDOW:,}); change = after − before (signed). "
              f"Rolling = trailing {SHIFT_ROLL:,}-step accuracy inside the after window: lowest value and last value. "
              "Budget % = spend as % of B over the two windows and over each half of the stream, [0, mid) and [mid, n). The Oracle row shows "
              "how much of the accuracy change is the topic mix itself. The controller is not tuned for the shift.", REGRET_CAVEAT, ""]
        if smoke:
            L += ["SMOKE runs stop at T steps, before the shift midpoint, so every window is `missing` here.", ""]
        for t in d["shift_windows"].values():
            L += [f"### Shift, budget q = {t['q']:.2f} (B = {t['B']:.4f})", "",
                  "| Method | Accuracy before % | Accuracy after % | Change (pts) | Rolling min after % | "
                  "Rolling end after % | % of budget, window before | % of budget, window after | "
                  "% of budget, first half | % of budget, second half | Seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, r in t["rows"].items():
                L.append(f"| {'Oracle' if m == 'oracle' else m} | {_pm(r['acc_pre'], 1, 2)} | {_pm(r['acc_post'], 1, 2)} | "
                         f"{_signed(r['change'])} | {_pm(r['roll_min_post'], 1, 2)} | {_pm(r['roll_end_post'], 1, 2)} | "
                         f"{_pm(r['budget_pre'], 1, 1)} | {_pm(r['budget_post'], 1, 1)} | "
                         f"{_pm(r['budget_half1'], 1, 1)} | {_pm(r['budget_half2'], 1, 1)} | {r['seeds']}/{expected} |")
            L.append("")
    L += [f"Missing or stale runs: {len(missing)}" + (
        f" ({', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''})" if missing else ""), ""]
    return "\n".join(L) + "\n"


def ablation_data(cfg: dict, smoke: bool, inputs: RoutingInputs) -> tuple[dict, dict, list[str], list[dict], Path]:
    """Load the ablation runs and the main-study runs they are compared with; returns the render data,
    JSON-able extras, missing/stale names, provenance rows and the results dir."""
    results_dir, specs = plan_routing_runs(cfg, smoke)
    stats, missing, prov = collect_stats(results_dir, specs, inputs)
    main_cfg = load_main_config(cfg)
    reuse = cfg["main_reuse"]
    fixed_labels = [m for m, v in main_cfg["methods"].items() if v.get("controller") == "fixed"]
    need = {reuse["default"], reuse["committee_nb3"], *fixed_labels}
    _, main_specs = plan_routing_runs({**main_cfg, "methods": {m: main_cfg["methods"][m] for m in need}}, smoke)
    main_dir = Path(cfg["smoke"]["main_results_dir"] if smoke else cfg["main_results_dir"])
    main_stats, main_missing, main_prov = collect_stats(main_dir, main_specs, inputs)
    q0 = float(cfg["budgets"][0])
    qs = [float(q) for q in main_cfg["budgets"]]

    def spec(stream, q):
        return RoutingSpec(stream, "_", "_", 0, q, {}, cfg.get("features", "embed+cat"), arms=tuple(cfg["arms"]))

    B_main = {q: inputs.budget(spec("iid", q)) for q in qs}
    default = f"default (`{reuse['default']}`)"
    ablation = {default: main_stats.get(("iid", reuse["default"], q0), [])}
    for lab in fixed_labels:
        ablation[f"controller off (`{lab}`)"] = main_stats.get(("iid", lab, None), [])
    ablation["controller off, fair (`controller_off_fair`)"] = stats.get(("iid", "controller_off_fair", None), [])
    for lab in ("eta_small", "eta_large", "single_nb1"):
        ablation[lab] = stats.get(("iid", lab, q0), [])
    ablation[f"committee_nb3 (`{reuse['committee_nb3']}`)"] = main_stats.get(("iid", reuse["committee_nb3"], q0), [])
    for lab in ("cat_only", "gamma_0.05", "exp3_correctness"):
        ablation[lab] = stats.get(("iid", lab, q0), [])
    fixed = {lab: main_stats.get(("iid", lab, None), []) for lab in fixed_labels}
    fixed["controller_off_fair"] = stats.get(("iid", "controller_off_fair", None), [])  # X18: λ_max = 2
    on = {q: main_stats.get(("iid", reuse["default"], q), []) for q in qs}
    data = {"ablation": ablation, "default": default, "fixed": fixed, "on": on, "B_main": B_main,
            "B_ablation": B_main[q0], "shift": None, "shift_windows": {},
            "order_ok_iid": same_order([*ablation.values(), *on.values()]), "order_ok_shift": None}
    sblk = next((b for b in config_blocks(cfg) if "shift" in b["streams"]), None)
    if sblk is not None:
        methods = list(sblk["methods"])
        budgeted = {m for m in methods if is_budgeted(sblk, m)}
        sq = [float(q) for q in sblk["budgets"]]
        B = {("shift", q): inputs.budget(spec("shift", q)) for q in sq}
        data["shift"] = build_tables(stats, methods, budgeted, ["shift"], sq, B)
        data["order_ok_shift"] = data["shift"]["same_order_within_seed"]
        data["shift_windows"] = build_shift_windows(stats, [m for m in SHIFT_METHODS if m in methods], sq, B)
    extras = {"ablation_rows": build_ablation_table(ablation, default, data["B_ablation"]),
              "controller_on_off": match_controller_off(fixed, on, B_main),
              "shift_windows": data["shift_windows"], "shift_tables": data["shift"],
              "same_order_within_seed": {"iid": data["order_ok_iid"], "shift": data["order_ok_shift"]}}
    return data, extras, missing + [f"main: {m}" for m in main_missing], prov + main_prov, results_dir


def main_ablations(cfg: dict, smoke: bool) -> None:
    data, extras, missing, runs, results_dir = ablation_data(cfg, smoke, RoutingInputs())
    report = render_ablations(data, cfg, smoke, missing)
    provenance = summarize_provenance(runs, git_info())
    if provenance is not None:
        report += (f"## Provenance\n\nRuns: {provenance['n_runs']}; dirty runs: {provenance['dirty_runs']}; commits: "
                   f"{', '.join(f'{c} ({n})' for c, n in sorted(provenance['commits'].items()))}; "
                   f"current HEAD: {provenance['head']}.\n")
        for w in provenance["warnings"]:
            report += f"\nWARNING: {w}\n"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.md").write_text(report)
    (results_dir / "summary.json").write_text(json.dumps(
        {"smoke": smoke, "arms": cfg["arms"], "missing": missing, "provenance": provenance, **extras},
        indent=2, default=str))
    print(report)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    smoke = a.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(a.config.read_text())
    if cfg.get("main_config"):
        return main_ablations(cfg, smoke)
    results_dir, _ = plan_routing_runs(cfg, smoke)
    inputs = RoutingInputs()
    stats, B, missing, runs = load_stats(results_dir, cfg, smoke, inputs)
    methods = list(cfg["methods"])
    budgeted = {m for m in methods if is_budgeted(cfg, m)}
    result = build_tables(stats, methods, budgeted, list(cfg["streams"]), [float(q) for q in cfg["budgets"]], B)
    provenance = summarize_provenance(runs, git_info())
    expected = len(cfg["smoke"]["seeds"] if smoke else cfg["seeds"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report = render(result, cfg, smoke, expected, missing, provenance)
    (results_dir / "summary.md").write_text(report)
    (results_dir / "summary.json").write_text(json.dumps(
        {"smoke": smoke, "arms": cfg["arms"], "lam_eval": LAM_EVAL, "missing": missing,
         "provenance": provenance, **result}, indent=2, default=str))
    print(report)


if __name__ == "__main__":
    main()

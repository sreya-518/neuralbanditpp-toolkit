"""Reproduction check: accuracy / regret targets and qualitative claims (a)-(f) (PLAN.md 3.4).

python experiments/check_reproduction.py --config experiments/configs/reproduction.yaml [--smoke]
Writes <results_dir>/reproduction_report.md and .json. Missing runs never crash the report.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import (  # noqa: E402
    OFFLINE_ACCURACY, last_window_accuracy, mean_ci95, stabilization_time,
)
from src.results_io import git_info, load_run, run_exists, stale_fields  # noqa: E402

# Stationary accuracy on the last 100k steps (paper Sec. 5 / PLAN 3.4), tolerance in absolute accuracy.
ACCURACY_TARGETS: dict[str, float] = {"nb2": 0.76, "nb3": 0.73, "cts": 0.73, "linucb": 0.72, "banditron": 0.57}
ACCURACY_TOL = 0.03
# Figure 1 regret at T (eyeballed). Point targets: +-20%. Range (stationary): widened by 10% each side.
REGRET_TARGETS: dict[tuple[str, str], float] = {
    ("covertype", "random"): 2.0e6, ("covertype", "banditron"): 0.95e6,
    ("covertype_drift", "linucb"): 1.5e6, ("covertype_drift", "cts"): 1.5e6,
    ("covertype_drift", "banditron"): 1.05e6, ("covertype_drift", "nb2"): 0.75e6,
    ("covertype_drift", "nb3"): 0.65e6,
}
REGRET_TOL = 0.20
REGRET_RANGE = (0.45e6, 0.55e6)
REGRET_RANGE_ALGOS = ("linucb", "cts", "nb2", "nb3")
REGRET_RANGE_WIDEN = 0.10
STAB_MAX_FRAC = 0.7  # claim (f): re-stabilize within 0.7 P (= 350k of P = 500k)
ALGOS = ("random", "banditron", "linucb", "cts", "nb2", "nb3")
ENVS = ("covertype", "covertype_drift")
STAT, DRIFT = "covertype", "covertype_drift"
CLAIM_TEXT = {
    "a": "Stationary: NB2 has the lowest regret, at T and at P/2 (fastest convergence)",
    "b": "Stationary: Banditron has higher regret than LinUCB, CTS, NB2 and NB3",
    "c": "Drift: LinUCB and CTS beat Banditron at t = P but are worse than it at T",
    "d": "Drift: NB2 and NB3 end with lower regret than Banditron",
    "e": "Drift: NB3 ends with lower regret than NB2",
    "f": "Drift: NB2 and NB3 re-stabilize within 0.7 P steps after every drift",
}
CLAIM_NEEDS = {
    "a": ALGOS, "b": ("banditron", "linucb", "cts", "nb2", "nb3"), "c": ("linucb", "cts", "banditron"),
    "d": ("nb2", "nb3", "banditron"), "e": ("nb2", "nb3"), "f": ("nb2", "nb3"),
}
CLAIM_ENV = {"a": STAT, "b": STAT, "c": DRIFT, "d": DRIFT, "e": DRIFT, "f": DRIFT}


def _regret_at(rewards: np.ndarray, t: int) -> np.ndarray:
    """Per-seed cumulative regret after t steps: acc*t - sum of rewards (P3)."""
    return OFFLINE_ACCURACY * t - rewards[:, :t].sum(axis=1, dtype=np.float64)


def _ci(values: np.ndarray) -> tuple[float, float]:
    return mean_ci95(values)


def evaluate(curves: dict[tuple[str, str], np.ndarray], drift_period: int) -> dict:
    """Accuracy, regret and claims from `curves[(env, algo)]` = (seeds, T) reward arrays.

    Claims whose runs are missing are None ("n/a"). All time points scale with `drift_period` P.
    """
    P = drift_period
    T = max((c.shape[1] for c in curves.values()), default=0)
    mean_reg = {k: float(_regret_at(c, c.shape[1]).mean()) for k, c in curves.items()}

    def at(env: str, algo: str, t: int) -> float:
        c = curves[(env, algo)]
        return float(_regret_at(c, min(t, c.shape[1])).mean())

    accuracy: dict[str, dict] = {}
    for algo in ALGOS:
        tgt = ACCURACY_TARGETS.get(algo)  # Random has no paper accuracy
        if (STAT, algo) not in curves:
            accuracy[algo] = {"n": 0, "mean": None, "ci": None, "target": tgt, "diff": None, "pass": None}
            continue
        accs = np.array([last_window_accuracy(r) for r in curves[(STAT, algo)]])
        m, h = _ci(accs)
        diff = None if tgt is None else m - tgt
        accuracy[algo] = {"n": len(accs), "mean": m, "ci": h, "target": tgt, "diff": diff,
                          "pass": None if tgt is None else bool(abs(diff) <= ACCURACY_TOL + 1e-12)}

    regret: dict[str, dict] = {}
    for env in ENVS:
        for algo in ALGOS:
            key = f"{env}/{algo}"
            if (env, algo) not in curves:
                regret[key] = {"n": 0, "mean": None, "ci": None, "target": None, "diff_pct": None, "pass": None}
                continue
            c = curves[(env, algo)]
            m, h = _ci(_regret_at(c, c.shape[1]))
            row = {"n": c.shape[0], "mean": m, "ci": h, "target": None, "target_range": None,
                   "diff_pct": None, "pass": None}
            if (env, algo) in REGRET_TARGETS:
                tgt = REGRET_TARGETS[(env, algo)]
                row.update(target=tgt, diff_pct=100 * (m - tgt) / tgt)
                row["pass"] = bool(abs(m - tgt) <= REGRET_TOL * tgt)
            elif env == STAT and algo in REGRET_RANGE_ALGOS:
                lo, hi = REGRET_RANGE
                mid = (lo + hi) / 2
                row.update(target=mid, target_range=list(REGRET_RANGE), diff_pct=100 * (m - mid) / mid)
                row["pass"] = bool(lo * (1 - REGRET_RANGE_WIDEN) <= m <= hi * (1 + REGRET_RANGE_WIDEN))
            regret[key] = row

    def have(claim: str) -> bool:
        return all((CLAIM_ENV[claim], a) in curves for a in CLAIM_NEEDS[claim])

    claims: dict[str, bool | None] = {k: None for k in "abcdef"}
    details: dict = {"stabilization": {}, "mean_regret_at_T": {f"{e}/{a}": v for (e, a), v in mean_reg.items()}}
    if have("a"):
        claims["a"] = all(
            min(ALGOS, key=lambda x: at(STAT, x, t)) == "nb2" for t in (T, P // 2))
    if have("b"):
        bt = at(STAT, "banditron", T)
        claims["b"] = all(bt > at(STAT, a, T) for a in ("linucb", "cts", "nb2", "nb3"))
    if have("c"):
        claims["c"] = all(
            at(DRIFT, a, P) < at(DRIFT, "banditron", P) and at(DRIFT, a, T) > at(DRIFT, "banditron", T)
            for a in ("linucb", "cts"))
    if have("d"):
        claims["d"] = all(at(DRIFT, a, T) < at(DRIFT, "banditron", T) for a in ("nb2", "nb3"))
    if have("e"):
        claims["e"] = at(DRIFT, "nb3", T) < at(DRIFT, "nb2", T)
    if have("f"):
        window = max(1, P // 10)
        limit = STAB_MAX_FRAC * P
        ok = True
        for algo in ("nb2", "nb3"):
            mean_curve = curves[(DRIFT, algo)].astype(np.float64).mean(axis=0)
            n = len(mean_curve)
            times: dict = {}
            evaluated = 0
            for k in range(1, (n - 1) // P + 1):
                if k * P < window:
                    continue
                s = stabilization_time(mean_curve, k * P, window=window, tol=0.02)
                censored = k * P + limit + window > n
                if s is not None:
                    times[k * P] = s
                    evaluated += 1
                    ok &= s <= limit
                elif censored:  # recovery could not be observed within T: not a failure
                    times[k * P] = {"censored": max(0, n - k * P - window)}
                else:
                    times[k * P] = None
                    evaluated += 1
                    ok = False
            details["stabilization"][algo] = times
            ok &= evaluated > 0
        claims["f"] = bool(ok)
    return {"accuracy": accuracy, "regret": regret, "claims": claims, "details": details}


def load_curves(results_dir: Path, cfg: dict, smoke: bool) -> tuple[dict, dict, list[str], list[dict]]:
    """Reward arrays for every (env, algo) with >= 1 matching seed on disk, seeds found, missing runs,
    and per loaded run its provenance (commit[:7], dirty flag, numpy, numba versions).

    A run whose saved T / drift_period / hparams differ from the config is "stale": listed as missing.
    """
    from experiments.launch_reproduction import plan_runs

    _, specs = plan_runs(cfg, smoke)
    rows: dict[tuple[str, str], list[np.ndarray]] = {(e, a): [] for e in cfg["envs"] for a in cfg["algos"]}
    missing: list[str] = []
    provenance: list[dict] = []
    for s in specs:
        name = f"{s.env}/{s.algo}/seed_{s.seed}"
        if not run_exists(results_dir, s.env, s.algo, s.seed):
            missing.append(name)
        elif (stale := stale_fields(results_dir, s)):
            missing.append(f"{name} (stale: {', '.join(stale)})")
        else:
            result, meta = load_run(results_dir, s.env, s.algo, s.seed)
            rows[(s.env, s.algo)].append(result.rewards)
            provenance.append({"commit": str(meta.get("git_commit", "unknown"))[:7],
                               "dirty": bool(meta.get("git_dirty", False)),
                               "numpy": str(meta.get("numpy", "unknown")),
                               "numba": str(meta.get("numba", "unknown"))})
    curves = {k: np.stack(v) for k, v in rows.items() if v}
    found = {f"{e}/{a}": len(v) for (e, a), v in rows.items()}
    return curves, found, missing, provenance


def summarize_provenance(runs: list[dict], head: dict) -> dict:
    """Commit -> run count, dirty-run count, library versions, and warnings about mixed/dirty/old runs."""
    commits: dict[str, int] = {}
    for r in runs:
        commits[r["commit"]] = commits.get(r["commit"], 0) + 1
    dirty = sum(1 for r in runs if r["dirty"])
    head7 = str(head.get("commit", "unknown"))[:7]
    warnings = []
    if len(commits) > 1:
        warnings.append(f"runs come from {len(commits)} different commits")
    if dirty:
        warnings.append(f"{dirty} run(s) were produced from a dirty working tree")
    if runs and head7 != "unknown":
        other = sorted(c for c in commits if c != head7)
        if other:
            warnings.append(f"run commit(s) {', '.join(other)} differ from the current HEAD {head7}")
    return {"n_runs": len(runs), "commits": commits, "dirty_runs": dirty,
            "numpy": sorted({r["numpy"] for r in runs}), "numba": sorted({r["numba"] for r in runs}),
            "head": head7, "warnings": warnings}


def _pm(m, h, scale=1.0, nd=3) -> str:
    if m is None:
        return "missing"
    return f"{m * scale:.{nd}f} ± {h * scale:.{nd}f}" if not math.isnan(h) else f"{m * scale:.{nd}f} ± n/a"


def _pass(v, smoke: bool) -> str:
    if smoke:
        return "n/a (smoke)"
    return "n/a (missing runs)" if v is None else ("PASS" if v else "FAIL")


def render_report(result: dict, found: dict, missing: list[str], expected: int, smoke: bool, P: int,
                  provenance: dict | None = None) -> str:
    L = [f"# Reproduction report{' (SMOKE: tiny T, targets not meaningful)' if smoke else ''}", "",
         f"Drift period P = {P:,}. Seed counts below; expected {expected} per (env, algo).", "",
         "## Runs found", "", "| Env | Algorithm | Seeds found |", "|---|---|---|"]
    L += [f"| {k.split('/')[0]} | {k.split('/')[1]} | {n}/{expected} |" for k, n in found.items()]
    L += ["", f"Missing runs: {len(missing)}" + (f" ({', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''})"
                                                if missing else ""), ""]
    def _paper_regret(r: dict) -> str:
        if r["target"] is None:
            return "—"
        if r.get("target_range"):
            return f"{r['target_range'][0] / 1e6:.2f}–{r['target_range'][1] / 1e6:.2f}M"
        return f"{r['target'] / 1e6:.2f}M"

    def _regret(r: dict) -> str:
        return "missing" if r["mean"] is None else f"{_pm(r['mean'], r['ci'], 1e-6, 3)}M"

    L += ["## Summary, stationary covertype", "",
          "| Algorithm | Accuracy last 100k (%) | Paper (%) | Difference (pts) | Regret at T | Paper regret (≈) |",
          "|---|---|---|---|---|---|"]
    for algo, r in result["accuracy"].items():
        paper = "—" if r["target"] is None else f"{100 * r['target']:.0f}"
        diff = "—" if r["diff"] is None else f"{100 * r['diff']:+.1f}"
        reg = result["regret"][f"{STAT}/{algo}"]
        L.append(f"| {algo} | {_pm(r['mean'], r['ci'], 100, 1)} | {paper} | {diff} | {_regret(reg)} | "
                 f"{_paper_regret(reg)} |")
    L += ["", "Accuracy is mean ± 95% CI over seeds; Difference = ours − paper, in percentage points.", ""]
    L += ["## Regret at T, both streams (vs 0.93-accuracy offline classifier)", "",
          "| Env | Algorithm | Regret at T (mean ± 95% CI) | Paper (≈) | Difference (%) |",
          "|---|---|---|---|---|"]
    for key, r in result["regret"].items():
        env, algo = key.split("/")
        diff = "—" if r["diff_pct"] is None else f"{r['diff_pct']:+.1f}"
        L.append(f"| {env} | {algo} | {_regret(r)} | {_paper_regret(r)} | {diff} |")
    L += ["", "Paper regret values are read off Figure 1 by eye. For range targets, "
              "Difference (%) is measured from the range midpoint."]
    L += ["", "## Qualitative claims", "", "| Claim | Statement | Pass |", "|---|---|---|"]
    L += [f"| ({k}) | {CLAIM_TEXT[k]} | {_pass(v, smoke)} |" for k, v in result["claims"].items()]
    stab = result["details"]["stabilization"]
    if stab:
        L += ["", "## Re-stabilization (steps after drift, seed-mean curve)", ""]
        def _fmt(s) -> str:
            if isinstance(s, dict):
                return f"censored (>{s['censored'] // 1000}k observable)"
            return "never" if s is None else str(s)
        L += [f"- {a}: " + ", ".join(f"drift@{d:,}: {_fmt(s)}" for d, s in t.items())
              for a, t in stab.items()]
    if provenance is not None:
        L += ["", "## Provenance", "", "| Commit | Runs |", "|---|---|"]
        L += [f"| {c} | {n} |" for c, n in sorted(provenance["commits"].items())]
        L += ["", f"Runs: {provenance['n_runs']}; dirty runs: {provenance['dirty_runs']}; "
                  f"numpy: {', '.join(provenance['numpy']) or 'n/a'}; numba: {', '.join(provenance['numba']) or 'n/a'}; "
                  f"current HEAD: {provenance['head']}."]
        for w in provenance["warnings"]:
            L += ["", f"WARNING: {w}"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    smoke = a.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(a.config.read_text())
    results_dir = Path(cfg["smoke"]["results_dir"]) if smoke else Path("results")
    P = int(cfg["smoke"]["drift_period"] if smoke else cfg["drift_period"])
    curves, found, missing, runs = load_curves(results_dir, cfg, smoke)
    provenance = summarize_provenance(runs, git_info())
    result = evaluate(curves, P)
    expected = len(cfg["smoke"]["seeds"] if smoke else cfg["seeds"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report = render_report(result, found, missing, expected, smoke, P, provenance)
    (results_dir / "reproduction_report.md").write_text(report)
    (results_dir / "reproduction_report.json").write_text(json.dumps(
        {"smoke": smoke, "drift_period": P, "seeds_found": found, "missing": missing, "provenance": provenance, **result}, indent=2, default=str))
    print(report)


if __name__ == "__main__":
    main()

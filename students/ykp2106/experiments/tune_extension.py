"""Tune the routing controller and baselines on held-out seeds (EXTENSION X17).

python experiments/tune_extension.py [--config experiments/configs/extension.yaml] [--workers N]
    [--results-dir results/routing_tuning]

Stage 1: eta in {0.001, 0.01, 0.1} for ca_nb2 (shared by every budget-controlled method).
Stage 2 (eta fixed at the stage-1 choice): alpha in {0.05, 0.1, 0.5} for ca_linucb, v in {0.05, 0.1, 0.5}
for ca_lints. Seeds 1000-1002 only, stream iid, budget q = 0.5, full T, lambda_max from the config.
Criterion: among settings with mean % of budget spent within 100 +- 5, the highest mean accuracy;
if none qualifies, the spend closest to 100. Ties -> the smaller value.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_routing import RoutingInputs, RoutingSpec, execute_routing_run, load_routing_run  # noqa: E402
from src.routing_metrics import accuracy, budget_spent_pct, lam_at_cap_pct  # noqa: E402

TUNING_SEEDS: tuple[int, ...] = (1000, 1001, 1002)
TUNING_STREAM = "iid"
TUNING_Q = 0.5
SPEND_TOL = 5.0
ETA_GRID: tuple[float, ...] = (0.001, 0.01, 0.1)
STAGE2: dict[str, tuple[str, tuple[float, ...]]] = {
    "ca_linucb": ("alpha", (0.05, 0.1, 0.5)),
    "ca_lints": ("v", (0.05, 0.1, 0.5)),
}
_INPUTS: RoutingInputs | None = None


def select_best_setting(rows: dict[float, dict]) -> float:
    """rows: value -> {"accuracy", "spend_pct"} (means over seeds). See the module docstring."""
    inside = [v for v, r in rows.items() if abs(r["spend_pct"] - 100.0) <= SPEND_TOL + 1e-12]
    if inside:
        return min(inside, key=lambda v: (-rows[v]["accuracy"], v))
    return min(rows, key=lambda v: (abs(rows[v]["spend_pct"] - 100.0), v))


def _init_worker() -> None:
    global _INPUTS
    os.environ["NUMBA_NUM_THREADS"] = "1"
    _INPUTS = RoutingInputs()
    _INPUTS.data  # noqa: B018 - load once per worker


def _work(args: tuple) -> None:
    spec, results_dir = args
    execute_routing_run(spec, Path(results_dir), _INPUTS)


def _specs(algo: str, param: str, values, base_hp: dict, arms: tuple) -> dict[float, list[RoutingSpec]]:
    out = {}
    for v in values:
        hp = {**base_hp, param: float(v)}
        out[float(v)] = [RoutingSpec(TUNING_STREAM, f"{algo}_{param}{v}", algo, s, TUNING_Q, hp, arms=arms)
                         for s in TUNING_SEEDS]
    return out


def _run_all(specs: list[RoutingSpec], results_dir: Path, workers: int | None) -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        list(ex.map(_work, [(s, str(results_dir)) for s in specs]))


def _table(grid: dict[float, list[RoutingSpec]], results_dir: Path) -> dict[float, dict]:
    rows = {}
    for v, specs in grid.items():
        acc, spend, cap, lmax = [], [], [], []
        for s in specs:
            arr, meta = load_routing_run(results_dir, s)
            acc.append(accuracy(arr["correct"]))
            spend.append(budget_spent_pct(arr["cost_norm"], meta["B"]))
            cap.append(lam_at_cap_pct(arr["lam"], meta["lambda_max"]))
            lmax.append(float(np.nanmax(arr["lam"])))
        rows[v] = {"accuracy": float(np.mean(acc)), "spend_pct": float(np.mean(spend)),
                   "lam_at_cap_pct": float(np.mean(cap)), "max_lam": float(max(lmax)),
                   "per_seed_max_lam": lmax, "per_seed_accuracy": acc,
                   "per_seed_spend_pct": spend, "per_seed_lam_at_cap_pct": cap}
    return rows


def _write(results_dir: Path, name: str, algo: str, param: str, rows: dict, best: float, extra: dict) -> None:
    out = {"algo": algo, "param": param, "stream": TUNING_STREAM, "budget_q": TUNING_Q, "T": None,
           "seeds": list(TUNING_SEEDS), "criterion": f"spend within 100 +- {SPEND_TOL}% -> max accuracy; "
           "else spend closest to 100; ties -> smaller value", **extra,
           "rows": {str(v): r for v, r in rows.items()}, "chosen": best}
    (results_dir / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(f"\n{algo} ({param}), seeds {list(TUNING_SEEDS)}, q = {TUNING_Q}, full T")
    print(f"  {'value':<7} {'accuracy %':>10} {'spend %':>9} {'lam at cap %':>13} {'max lam':>8}")
    for v, r in rows.items():
        print(f"  {v:<7} {100 * r['accuracy']:10.2f} {r['spend_pct']:9.1f} {r['lam_at_cap_pct']:13.1f} {r['max_lam']:8.3f}"
              f"{'  <- chosen' if v == best else ''}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("experiments/configs/extension.yaml"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results/routing_tuning"))
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    arms = tuple(cfg["arms"])
    lmax = float(cfg["controller"]["lambda_max"])
    runs = a.results_dir / "runs"
    a.results_dir.mkdir(parents=True, exist_ok=True)

    eta_grid = _specs("ca_nb2", "eta", ETA_GRID, {"controller": "budget", "lambda_max": lmax}, arms)
    _run_all([s for v in eta_grid.values() for s in v], runs, a.workers)
    eta_rows = _table(eta_grid, runs)
    eta = select_best_setting(eta_rows)
    _write(a.results_dir, "eta_ca_nb2", "ca_nb2", "eta", eta_rows, eta, {"lambda_max": lmax})

    grids = {algo: _specs(algo, param, vals, {"controller": "budget", "eta": eta, "lambda_max": lmax}, arms)
             for algo, (param, vals) in STAGE2.items()}
    _run_all([s for g in grids.values() for v in g.values() for s in v], runs, a.workers)
    chosen = {"eta": eta}
    for algo, (param, _) in STAGE2.items():
        rows = _table(grids[algo], runs)
        best = select_best_setting(rows)
        chosen[param] = best
        _write(a.results_dir, f"{param}_{algo}", algo, param, rows, best, {"eta": eta, "lambda_max": lmax})
    (a.results_dir / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print(f"\nchosen: {chosen}")


if __name__ == "__main__":
    main()

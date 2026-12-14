"""Tune LinUCB alpha and CTS v (REPRODUCTION BL3) on held-out seeds, stationary covertype.

python experiments/tune_baselines.py [--workers N] [--results-dir results/tuning]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run import RunSpec, execute_run  # noqa: E402
from src.envs.covertype import CovertypeData, load_covertype  # noqa: E402
from src.results_io import load_run  # noqa: E402

GRID: dict[str, dict[str, list[float]]] = {
    "linucb": {"alpha": [0.05, 0.1, 0.25, 0.5, 1.0]},
    "cts": {"v": [0.01, 0.05, 0.1, 0.25, 0.5]},
}
TUNING_SEEDS: tuple[int, ...] = (1000, 1001, 1002)
TUNING_T = 100_000
ENV = "covertype"

_DATA: CovertypeData | None = None


def select_best(scores: dict[float, list[float]]) -> float:
    """Value with the highest mean total reward; ties go to the smaller value."""
    return min(scores, key=lambda v: (-float(np.mean(scores[v])), v))


def _init_worker() -> None:
    global _DATA
    _DATA = load_covertype()


def _work(args: tuple[str, str, float, int, str]) -> None:
    algo, param, value, seed, results_dir = args
    spec = RunSpec(ENV, algo, seed, TUNING_T, {param: value})
    execute_run(spec, Path(results_dir) / f"{param}_{value}", _DATA)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results/tuning"))
    a = p.parse_args(argv)
    jobs = [
        (algo, param, v, s, str(a.results_dir))
        for algo, g in GRID.items() for param, vals in g.items() for v in vals for s in TUNING_SEEDS
    ]
    with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
        list(ex.map(_work, jobs))

    for algo, g in GRID.items():
        (param, vals), = g.items()
        scores: dict[float, list[float]] = {}
        for v in vals:
            scores[v] = [
                float(load_run(a.results_dir / f"{param}_{v}", ENV, algo, s)[0].rewards.sum())
                for s in TUNING_SEEDS
            ]
        best = select_best(scores)
        out = {"algo": algo, "param": param, "T": TUNING_T, "seeds": list(TUNING_SEEDS),
               "totals": {str(v): t for v, t in scores.items()}, "chosen": best}
        (a.results_dir / f"{algo}.json").write_text(json.dumps(out, indent=2))
        print(f"\n{algo} ({param}), T={TUNING_T}, seeds={list(TUNING_SEEDS)}")
        for v, t in scores.items():
            print(f"  {v:<6} mean total reward {np.mean(t):10.1f}{'  <- chosen' if v == best else ''}")


if __name__ == "__main__":
    main()

"""Resumable parallel launcher: envs x algos x seeds from reproduction.yaml.

python experiments/launch_reproduction.py --config experiments/configs/reproduction.yaml [--smoke] [--workers N]
`SMOKE=1` in the environment also turns smoke mode on (T=20k, drift every 5k, results/smoke).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SLOWEST_FIRST: tuple[str, ...] = ("nb2", "nb3", "cts", "linucb", "banditron", "random")
_DATA = None


def plan_runs(config: dict, smoke: bool) -> tuple[Path, list]:
    """Results dir and the RunSpecs (slowest algorithms first) for envs x algos x seeds."""
    from experiments.run import RunSpec

    cfg = {**config, **config["smoke"]} if smoke else config
    results_dir = Path(config["smoke"]["results_dir"]) if smoke else Path("results")
    algos = sorted(cfg["algos"], key=lambda a: SLOWEST_FIRST.index(a) if a in SLOWEST_FIRST else -1)
    specs = [
        RunSpec(env, algo, int(seed), int(cfg["T"]), dict(cfg["algos"][algo]), int(cfg["drift_period"]))
        for algo in algos for env in cfg["envs"] for seed in cfg["seeds"]
    ]
    return results_dir, specs


def progress_line(n: int, total: int, env: str, algo: str, seed: int,
                  seconds: float | None = None, acc: float | None = None,
                  note: str = "", error: str | None = None) -> str:
    """One log line per run; `seconds is None` means skipped (already on disk), `error` means failed."""
    head = f"[{n:>3}/{total}] {env:<15}  {algo:<10} seed {seed:<3} "
    if error is not None:
        return head + f"FAILED ({error})"
    if seconds is None:
        return head + "skipped (exists)"
    return head + f"done in {seconds:.1f}s  last-100k acc {acc:.3f}" + (f"  {note}" if note else "")


def _init_worker() -> None:
    global _DATA
    os.environ["NUMBA_NUM_THREADS"] = "1"
    from src.envs.covertype import load_covertype
    _DATA = load_covertype()


def _work(args: tuple) -> tuple[float, float]:
    spec, results_dir = args
    from experiments.run import execute_run
    from src.metrics import last_window_accuracy
    from src.results_io import load_run

    meta = execute_run(spec, Path(results_dir), _DATA)
    rewards = load_run(Path(results_dir), spec.env, spec.algo, spec.seed)[0].rewards
    return float(meta["runtime_s"]), last_window_accuracy(rewards)


def main(argv: list[str] | None = None) -> int:
    """Run all missing/stale specs; returns 1 if any run failed (all others still complete)."""
    from src.results_io import run_exists, stale_fields

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args(argv)
    smoke = a.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(a.config.read_text())
    results_dir, specs = plan_runs(cfg, smoke)
    total, done = len(specs), 0
    todo: list[tuple] = []  # (spec, note)
    for s in specs:
        if not run_exists(results_dir, s.env, s.algo, s.seed):
            todo.append((s, ""))
            continue
        stale = stale_fields(results_dir, s)
        if stale:
            todo.append((s, f"rerun (stale: {', '.join(stale)})"))
        else:
            done += 1
            print(progress_line(done, total, s.env, s.algo, s.seed), flush=True)
    print(f"{'SMOKE ' if smoke else ''}reproduction: {total} runs, {len(todo)} to do -> {results_dir}", flush=True)
    if not todo:
        return 0
    os.environ["NUMBA_NUM_THREADS"] = "1"  # inherited by spawned workers before they import numba
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    failures: list[str] = []
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_work, (s, str(results_dir))): (s, note) for s, note in todo}
        for f in as_completed(futs):
            s, note = futs[f]
            done += 1
            try:
                seconds, acc = f.result()
            except Exception as e:  # noqa: BLE001 - keep the other runs going
                err = f"{type(e).__name__}: {e}"
                failures.append(f"{s.env}/{s.algo}/seed_{s.seed}: {err}")
                print(progress_line(done, total, s.env, s.algo, s.seed, error=err), flush=True)
                continue
            print(progress_line(done, total, s.env, s.algo, s.seed, seconds, acc, note), flush=True)
    if failures:
        print(f"\n{len(failures)} run(s) FAILED:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

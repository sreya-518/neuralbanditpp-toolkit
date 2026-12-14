"""Resumable parallel launcher for the routing study: streams x methods x budgets x seeds (extension.yaml).

python experiments/launch_extension.py --config experiments/configs/extension.yaml [--smoke] [--workers N]
`SMOKE=1` in the environment also turns smoke mode on (2 seeds, T = 2000, results/smoke_routing).
Budget-free methods (no `controller: budget`) run once per seed under `nobudget`; budget-controlled
ones run once per budget quantile q. The global `controller:` block (eta, lambda_max) is merged
only into methods with `controller: budget`.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.launch_reproduction import progress_line  # noqa: E402

# Slowest first, from 1-seed full-T timings (seed 1000, one core): ca_nb3 12.2 s, ca_linucb 3.8 s,
# ca_lints 3.5 s, nb3 3.3 s, ca_nb2 2.9 s, nb2 2.5 s, random 0.3 s. Unknown algos go first.
SLOWEST_FIRST: tuple[str, ...] = (
    "ca_nb3", "ca_linucb", "ca_lints", "nb3", "ca_nb2", "ca_nb1", "nb2",
    "random", "always_exp", "always_mid", "always_cheap",
)
_INPUTS = None


def method_hparams(config: dict, label: str) -> dict:
    """Registry hparams of one method: its own keys minus `algo` and `features` (a spec field), plus the
    global controller block when (and only when) `controller` is "budget"."""
    m = dict(config["methods"][label])
    m.pop("algo")
    m.pop("features", None)
    if m.get("controller") == "budget":
        m.update({k: v for k, v in (config.get("controller") or {}).items() if k not in m})
    return m


def is_budgeted(config: dict, label: str) -> bool:
    return config["methods"][label].get("controller") == "budget"


def load_main_config(config: dict) -> dict:
    """The main study's config named by `main_config` (relative paths resolve from the cwd, like results_dir)."""
    return yaml.safe_load(Path(config["main_config"]).read_text())


def config_blocks(config: dict) -> list[dict]:
    """Config-like blocks (streams, budgets, methods, controller, features): the top level, then an optional
    `shift` block that inherits arms / seeds / features / controller from the top level. `methods: main`
    in a block takes the methods and the controller block of `main_config` (task 11)."""
    blocks = [config] if config.get("methods") else []
    sub = config.get("shift")
    if sub:
        blk = {**{k: config[k] for k in ("arms", "features", "controller") if k in config}, **sub}
        if blk.get("methods") == "main":
            main = load_main_config(config)
            blk["methods"], blk["controller"] = main["methods"], main.get("controller")
        blocks.append(blk)
    return blocks


def _main_dir(config: dict, smoke: bool) -> Path | None:
    sm = config["smoke"] if smoke else config
    d = sm.get("main_results_dir") if smoke else config.get("main_results_dir")
    return Path(d) if d else None


def plan_routing_runs(config: dict, smoke: bool) -> tuple[Path, list]:
    """Results dir and the RoutingSpecs (slowest algorithms first). A (stream, label) whose results
    directory already exists under `main_results_dir` is skipped (the main study is never rerun)."""
    from experiments.run_routing import RoutingSpec

    sm = config["smoke"]
    seeds = sm["seeds"] if smoke else config["seeds"]
    T = int(sm["T"]) if smoke else config.get("T")
    results_dir = Path(sm["results_dir"]) if smoke else Path(config.get("results_dir", "results/routing"))
    main_dir = _main_dir(config, smoke)
    arms = tuple(config["arms"])

    def rank(algo: str) -> int:
        return SLOWEST_FIRST.index(algo) if algo in SLOWEST_FIRST else -1

    ranked = []
    for blk in config_blocks(config):
        features = blk.get("features", "embed+cat")
        for label, m in blk["methods"].items():
            algo = m["algo"]
            hp = method_hparams(blk, label)
            qs = [float(q) for q in blk["budgets"]] if is_budgeted(blk, label) else [None]
            for stream in blk["streams"]:
                if main_dir is not None and (main_dir / stream / label).is_dir():
                    continue
                for q in qs:
                    for seed in seeds:
                        ranked.append((rank(algo), RoutingSpec(stream, label, algo, int(seed), q, hp,
                                                               m.get("features", features), T, arms)))
    ranked.sort(key=lambda r: r[0])  # stable: config order within an algo
    return results_dir, [s for _, s in ranked]


def _init_worker() -> None:
    global _INPUTS
    os.environ["NUMBA_NUM_THREADS"] = "1"
    from experiments.run_routing import RoutingInputs
    _INPUTS = RoutingInputs()
    _INPUTS.data  # noqa: B018 - load once per worker


def _work(args: tuple) -> tuple[float, float]:
    spec, results_dir = args
    from experiments.run_routing import execute_routing_run, load_routing_run
    from src.routing_metrics import accuracy

    meta = execute_routing_run(spec, Path(results_dir), _INPUTS)
    arrays, _ = load_routing_run(Path(results_dir), spec)
    return float(meta["runtime_s"]), accuracy(arrays["correct"])


def _name(s) -> tuple[str, str]:
    from experiments.run_routing import budget_label
    return s.stream, f"{s.method}/{budget_label(s.budget_q)}"


def main(argv: list[str] | None = None, inputs=None) -> int:
    """Run all missing/stale specs; returns 1 if any run failed (all others still complete).

    `--workers 0` runs serially in this process (debugging, tests); `inputs` overrides the data source there.
    """
    global _INPUTS
    from experiments.run_routing import RoutingInputs, routing_run_exists, routing_stale_fields

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args(argv)
    smoke = a.smoke or os.environ.get("SMOKE") == "1"
    cfg = yaml.safe_load(a.config.read_text())
    results_dir, specs = plan_routing_runs(cfg, smoke)
    inputs = RoutingInputs() if inputs is None else inputs
    budgets: dict = {}  # B depends only on (stream, features, arms, q), not on the seed
    total, done = len(specs), 0
    todo: list[tuple] = []
    for s in specs:
        key = (s.stream, s.features, s.arms, s.budget_q)
        if key not in budgets:
            budgets[key] = inputs.budget(s)
        if not routing_run_exists(results_dir, s):
            todo.append((s, ""))
            continue
        stale = routing_stale_fields(results_dir, s, budgets[key])
        if stale:
            todo.append((s, f"rerun (stale: {', '.join(stale)})"))
        else:
            done += 1
            print(progress_line(done, total, *_name(s), s.seed), flush=True)
    print(f"{'SMOKE ' if smoke else ''}extension: {total} runs, {len(todo)} to do -> {results_dir}", flush=True)
    if not todo:
        return 0
    failures: list[str] = []

    def report(s, note: str, get) -> None:
        nonlocal done
        done += 1
        env, label = _name(s)
        try:
            seconds, acc = get()
        except Exception as e:  # noqa: BLE001 - keep the other runs going
            err = f"{type(e).__name__}: {e}"
            failures.append(f"{env}/{label}/seed_{s.seed}: {err}")
            print(progress_line(done, total, env, label, s.seed, error=err), flush=True)
            return
        print(progress_line(done, total, env, label, s.seed, seconds, acc, note), flush=True)

    if a.workers == 0:
        _INPUTS = inputs
        for s, note in todo:
            report(s, note, lambda s=s: _work((s, str(results_dir))))
    else:
        os.environ["NUMBA_NUM_THREADS"] = "1"  # inherited by spawned workers before they import numba
        workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
            futs = {ex.submit(_work, (s, str(results_dir))): (s, note) for s, note in todo}
            for f in as_completed(futs):
                s, note = futs[f]
                report(s, note, f.result)
    if failures:
        print(f"\n{len(failures)} run(s) FAILED:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

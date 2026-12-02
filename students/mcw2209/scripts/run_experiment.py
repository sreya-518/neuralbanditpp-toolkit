"""Expand an experiment file into (config, seed) runs and execute them in parallel.

    python scripts/run_experiment.py configs/experiments/exp1_reproduction.yaml --dry-run
    python scripts/run_experiment.py configs/experiments/exp1_reproduction.yaml --workers 8

Experiment file format:

    experiment: exp3_loo            # results/<experiment>/...
    seeds: 10                       # int n -> seeds 0..n-1, or an explicit list
    settings: [stationary, drift]   # drift sets env.drift_every = drift_every
    drift_every: 500000
    runs:
      - name: no_layernorm
        config: configs/nb1pp.yaml
        set: {params.net.norm: none}    # dotted overrides (optional)
        seeds: 3                        # per-run override (optional)
        settings: [stationary]          # per-run override (optional)
      - name: "nb1pp_c{params.hidden}_lr{params.lr}"
        config: configs/nb1pp.yaml
        grid: {params.hidden: [1, 5], params.lr: [0.0001, 0.001]}   # cartesian product

Each job is `python run.py --config <cfg> --seed <s> --name <exp>/<name>[_drift] --set ...`,
run with OMP/BLAS threads = 1. A job is skipped if its <seed>.json already exists, so
an interrupted sweep resumes by rerunning the same command. Job logs go to
results/<experiment>/_logs/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import dotted_to_nested, load_config  # noqa: E402

# Measured single-process us/step on the dev laptop (README). Used only for projections.
COST_US = {"nb1": 25, "nb2": 93, "nb3": 97, "linucb": 32, "lints": 33, "banditron": 11}
COST_US_PP = {"nb1": 94, "nb2": 325, "nb3": 330}


@dataclass
class Job:
    experiment: str
    name: str  # run name incl. _drift suffix
    config: str
    seed: int
    sets: dict = field(default_factory=dict)

    @property
    def full_name(self) -> str:
        return f"{self.experiment}/{self.name}"

    def result_path(self, out: Path) -> Path:
        return out / self.experiment / self.name / f"{self.seed}.json"

    def command(self, out: Path, horizon: int | None) -> list[str]:
        cmd = [sys.executable, str(ROOT / "run.py"), "--config", self.config, "--seed", str(self.seed),
               "--name", self.full_name, "--out", str(out), "--quiet"]
        for k, v in self.sets.items():
            cmd += ["--set", f"{k}={json.dumps(v)}"]
        if horizon:
            cmd += ["--horizon", str(horizon)]
        return cmd

    def resolved(self, horizon: int | None = None) -> dict:
        sets = dict(self.sets)
        if horizon:
            sets["env.horizon"] = horizon
        return load_config(ROOT / self.config, dotted_to_nested({**sets, "name": self.full_name}))


def _seeds(spec) -> list[int]:
    return list(range(spec)) if isinstance(spec, int) else [int(s) for s in spec]


def expand(spec: dict) -> list[Job]:
    exp = spec["experiment"]
    jobs = []
    for r in spec["runs"]:
        grid = r.get("grid") or {}
        keys = list(grid)
        combos = list(itertools.product(*(grid[k] for k in keys))) if keys else [()]
        for combo in combos:
            g = dict(zip(keys, combo))
            sets = {**(r.get("set") or {}), **g}
            name = r["name"]
            for k, v in g.items():  # plain replace: dotted keys would confuse str.format
                name = name.replace("{" + k + "}", str(v))
            for setting in r.get("settings", spec.get("settings", ["stationary"])):
                s = dict(sets)
                suffix = ""
                if setting == "drift":
                    s["env.drift_every"] = r.get("drift_every", spec.get("drift_every", 500_000))
                    suffix = "_drift"
                elif setting != "stationary":
                    raise ValueError(f"unknown setting {setting!r}")
                for seed in _seeds(r.get("seeds", spec.get("seeds", 10))):
                    jobs.append(Job(exp, name + suffix, r["config"], seed, s))
    names = [(j.name, j.seed) for j in jobs]
    if len(names) != len(set(names)):
        raise ValueError("duplicate (run name, seed) pairs in experiment file")
    return jobs


def projected_cpu_seconds(job: Job, horizon: int | None = None) -> float:
    cfg = job.resolved(horizon)
    algo = cfg["algorithm"]
    table = COST_US_PP if cfg["params"].get("net") else COST_US
    return table.get(algo, 100) * 1e-6 * cfg["env"]["horizon"]


def fmt_h(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment_files", nargs="+")
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1),
                   help="parallel runs (default: physical cores)")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--horizon", type=int, help="override horizon for every run (smoke tests)")
    p.add_argument("--drift-every", type=int, help="override drift interval of _drift runs (smoke tests)")
    p.add_argument("--speedup", type=float, default=3.3,
                   help="effective parallel speedup for projections (measured 3.3x for committee runs with 8 "
                        "workers on the 8-core dev laptop, memory-bandwidth bound)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = Path(a.out)

    jobs: list[Job] = []
    for f in a.experiment_files:
        with open(f) as fh:
            spec = yaml.safe_load(fh)
        if a.drift_every:
            spec["drift_every"] = a.drift_every
            for r in spec["runs"]:
                r.pop("drift_every", None)
        jobs += expand(spec)
    todo = [j for j in jobs if not j.result_path(out).exists()]
    cpu = sum(projected_cpu_seconds(j, a.horizon) for j in todo)

    by_run: dict[str, list[Job]] = {}
    for j in todo:
        by_run.setdefault(j.full_name, []).append(j)
    print(f"{len(jobs)} runs in total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    for name, js in by_run.items():
        c = sum(projected_cpu_seconds(j, a.horizon) for j in js)
        print(f"  {name:45s} seeds {[j.seed for j in js]}  ~{fmt_h(c)} CPU")
    print(f"Projected: {fmt_h(cpu)} CPU, ~{fmt_h(cpu / min(a.speedup, a.workers))} wall with {a.workers} workers "
          f"(assumes {min(a.speedup, a.workers):.0f}x effective speedup)")
    if a.dry_run or not todo:
        return

    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": str(ROOT)}
    t0 = time.time()
    failed = []

    def launch(job: Job) -> tuple[Job, int, float]:
        log = out / job.experiment / "_logs" / f"{job.name}_{job.seed}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        s = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run(job.command(out, a.horizon), cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        return job, rc, time.time() - s

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(launch, j) for j in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            job, rc, dt = fut.result()
            status = "ok" if rc == 0 else f"FAILED (exit {rc})"
            if rc != 0:
                failed.append(job)
            print(f"[{i}/{len(todo)}] {job.full_name} seed {job.seed}: {status} in {fmt_h(dt)}  "
                  f"(elapsed {fmt_h(time.time() - t0)})", flush=True)

    print(f"Done in {fmt_h(time.time() - t0)}. {len(todo) - len(failed)} ok, {len(failed)} failed.")
    for j in failed:
        print(f"  FAILED: {j.full_name} seed {j.seed} -> see {out / j.experiment / '_logs' / f'{j.name}_{j.seed}.log'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""Run experiments described by a YAML config, one process per (algorithm, seed).

Config format (see experiments/*.yaml):

    name: stationary
    stream: {T: 2500000, drift_every: null, drift_type: cycle, shuffle_seed: 0}
    seeds: [0, 1, 2, ...]          # or {start: 0, n: 10}
    algos:
      - {label: NB2, algo: nb2, gamma: 0.005, gamma_model: 0.1}
      - {label: LinUCB, algo: linucb, alpha: 0.5}

Each run is saved to results/raw/<name>/<label>/seed<k>.npz with the per-step rewards and the config used.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from .algos import run_algorithm
from .data import PROJECT_ROOT, load_covtype
from .env import StreamConfig, make_stream

RESULTS_DIR = PROJECT_ROOT / "results" / "raw"


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    seeds = cfg.get("seeds", [0])
    if isinstance(seeds, dict):
        seeds = list(range(seeds.get("start", 0), seeds.get("start", 0) + seeds["n"]))
    cfg["seeds"] = [int(s) for s in seeds]
    for a in cfg["algos"]:
        a.setdefault("label", a["algo"])
    return cfg


def run_one(stream_cfg: dict, algo_cfg: dict, seed: int, out_path: str | None = None):
    data = load_covtype()
    stream = make_stream(data, StreamConfig(seed=seed, **stream_cfg))
    params = {k: v for k, v in algo_cfg.items() if k not in ("label", "algo")}
    t0 = time.perf_counter()
    res = run_algorithm(algo_cfg["algo"], data, stream, seed=seed, **params)
    res["runtime_sec"] = time.perf_counter() - t0
    res["drift_points"] = stream.drift_points
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({"stream": stream_cfg, "algo": algo_cfg, "seed": seed})
        np.savez_compressed(out_path, meta=meta, **{k: np.asarray(v) for k, v in res.items()})
    return res


def run_experiment(cfg: dict, workers: int | None = None, overwrite: bool = False, out_dir=RESULTS_DIR):
    jobs = []
    for a in cfg["algos"]:
        for s in cfg["seeds"]:
            path = Path(out_dir) / cfg["name"] / a["label"] / f"seed{s}.npz"
            if path.exists() and not overwrite:
                continue
            jobs.append((cfg["stream"], a, s, str(path)))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[{cfg['name']}] {len(jobs)} runs on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        for f in as_completed(futs):
            _, a, s, path = futs[f]
            res = f.result()
            acc = float(np.mean(res["rewards"][-100_000:]))
            print(f"  {a['label']:<12} seed {s:<3} done in {res['runtime_sec']:7.1f}s  last-100k acc {acc:.3f}", flush=True)


def load_results(name, label, out_dir=RESULTS_DIR):
    """Load all seeds of one algorithm: returns (rewards array (n_seeds, T), list of per-seed dicts)."""
    files = sorted((Path(out_dir) / name / label).glob("seed*.npz"))
    runs = [dict(np.load(f, allow_pickle=False)) for f in files]
    return np.stack([r["rewards"] for r in runs]), runs

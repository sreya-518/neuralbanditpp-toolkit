"""Run one bandit experiment:  python run.py --config configs/x.yaml --seed 0

Outputs, in results/<name>/:
  <seed>.csv        metrics every log_every steps (regrets, accuracies, EXP3 weights)
  <seed>.npz        per-step rewards and played arms, plus per-log-step arrays from
                    bandit.snapshot_arrays() (e.g. NB3 per-model counts)
  <seed>_state.pkl  final bandit state (weights, optimizer, EXP3), only for seeds in
                    `save_state_seeds` (default [0])
  <seed>.json       resolved config, seed, offset, git commit, summary. Written LAST, so
                    its existence marks a completed run.

A run is fully determined by (config, seed).

Overrides:  --set params.net.norm=none --set env.drift_every=500000 --name my_run
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from bandits import make_bandit
from env.metrics import Metrics, recovery_times
from env.stream import N_ARMS, Stream, load_covertype, random_offset

ROOT = Path(__file__).resolve().parent
SOURCE_PATHS = ["bandits", "env", "run.py", "data/prepare_covertype.py", "scripts", "configs"]

DEFAULTS = {
    "env": {
        "data": "data/processed/covertype_94.npz",
        "horizon": 2_500_000,
        "drift_every": None,
    },
    "log_every": 1000,
    "save_state_seeds": [0],
    "params": {},
}


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def dotted_to_nested(assignments: dict) -> dict:
    """{'params.net.norm': 'none'} -> {'params': {'net': {'norm': 'none'}}}"""
    out: dict = {}
    for key, value in assignments.items():
        d = out
        *parents, leaf = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = value
    return out


def parse_sets(items: list[str] | None) -> dict:
    """['a.b=1', 'c=none'] -> {'a.b': 1, 'c': 'none'} (values parsed as YAML)."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path) as f:
        cfg = deep_update(DEFAULTS, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    for key in ("name", "algorithm"):
        if key not in cfg:
            raise ValueError(f"config missing required key {key!r}")
    return cfg


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    # dirty = any modified OR untracked file under the source paths
    status = git("status", "--porcelain", "--untracked-files=all", "--", *SOURCE_PATHS)
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status), "dirty_files": status.splitlines() if status else []}


def seed_everything(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent generators for the stream offset and the bandit."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    ss_stream, ss_bandit = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(ss_stream), np.random.default_rng(ss_bandit)


def run(cfg: dict, seed: int, out_dir: str | Path | None = "results", data=None, verbose: bool = True) -> dict:
    env = cfg["env"]
    X, y = data if data is not None else load_covertype(ROOT / env["data"])
    stream_rng, bandit_rng = seed_everything(seed)
    stream = Stream(X, y, env["horizon"], random_offset(len(y), stream_rng), env["drift_every"])
    bandit = make_bandit(cfg["algorithm"], X.shape[1], N_ARMS, bandit_rng, **cfg["params"])
    metrics = Metrics(env["horizon"], cfg["log_every"])
    arms = np.zeros(env["horizon"], dtype=np.uint8)
    snaps: dict[str, list] = {}

    t0 = time.perf_counter()
    report_every = max(env["horizon"] // 10, 1)
    for t, x, label in stream:
        arm, prob = bandit.select(x)
        reward = float(arm == label)
        bandit.update(x, arm, reward, prob)
        arms[t] = arm
        if metrics.record(reward):
            metrics.snapshot(bandit.diagnostics())
            for k, v in bandit.snapshot_arrays().items():
                snaps.setdefault(k, []).append(v)
        if verbose and (t + 1) % report_every == 0:
            el = time.perf_counter() - t0
            s = metrics.summary()
            print(f"[{cfg['name']} seed={seed}] step {t + 1:,}  acc(last100k)={s['final_accuracy']:.4f}  "
                  f"regret93={s['regret_oracle93']:.0f}  {el:.0f}s ({el / (t + 1) * 1e6:.1f} us/step)", flush=True)
    wall = time.perf_counter() - t0

    summary = metrics.summary()
    summary["wall_seconds"] = wall
    summary["us_per_step"] = wall / env["horizon"] * 1e6
    summary["recovery_times"] = recovery_times(metrics.rewards, stream.drift_steps())
    record = {"config": cfg, "seed": seed, "offset": stream.offset, "git": git_info(), "summary": summary}

    if out_dir is not None:
        d = Path(out_dir) / cfg["name"]
        d.mkdir(parents=True, exist_ok=True)
        metrics.save(d / f"{seed}.csv")
        log_steps = metrics.to_frame()["step"].to_numpy()
        np.savez_compressed(
            d / f"{seed}.npz",
            rewards=metrics.rewards,
            arms=arms,
            labels=stream.labels.astype(np.uint8),
            log_steps=log_steps,
            **{k: np.stack(v) for k, v in snaps.items()},
        )
        if seed in (cfg.get("save_state_seeds") or []):
            with open(d / f"{seed}_state.pkl", "wb") as f:
                pickle.dump(bandit, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(d / f"{seed}.json", "w") as f:  # last: marks completion
            json.dump(record, f, indent=2, default=float)
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, help="override env.horizon (e.g. for timing)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="dotted override, YAML value; repeatable")
    p.add_argument("--name", help="override the run name (output subdirectory)")
    p.add_argument("--out", default="results")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    sets = parse_sets(a.set)
    if a.horizon:
        sets["env.horizon"] = a.horizon
    if a.name:
        sets["name"] = a.name
    cfg = load_config(a.config, dotted_to_nested(sets))
    rec = run(cfg, a.seed, a.out, verbose=not a.quiet)
    print(json.dumps(rec["summary"], indent=2, default=float))


if __name__ == "__main__":
    main()

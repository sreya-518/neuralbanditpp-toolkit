"""Experiment runner: algorithm registry, seeding convention and a thread-pool driver.

The compiled kernels release the GIL, so runs are executed in parallel threads
that share the (read-only) dataset arrays.

Seeding convention for run number ``s`` (0, 1, 2, ...):

* stream start position: ``numpy.random.default_rng(10_000 + s).integers(n)``
  ("each run began at a random position in the dataset", Allesiardo et al., 2014),
* network initialisation seed: ``20_000 + s``,
* seed of the run's random choices (exploration, EXP3 draws, reward noise): ``30_000 + s``.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import committee as C
from . import linear as LN
from .data import BanditDataset
from .env import ENV_NAMES

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# Committee of Allesiardo et al. (2014), Section 5: hidden sizes x learning steps.
PAPER_HIDDEN_SIZES = (1, 5, 25, 50, 100)
PAPER_LEARNING_STEPS = (0.01, 0.1, 1.0)


def paper_committee():
    """The 15 (hidden size, learning step) pairs of the original committee, hidden-major order."""
    hidden = [h for h in PAPER_HIDDEN_SIZES for _ in PAPER_LEARNING_STEPS]
    lrs = [lr for _ in PAPER_HIDDEN_SIZES for lr in PAPER_LEARNING_STEPS]
    return hidden, lrs


SELECT = {
    "exp3": C.SEL_EXP3_JOINT,
    "exp3_per_arm": C.SEL_EXP3_PER_ARM,
    "ewa": C.SEL_EWA_JOINT,
    "ewa_sample": C.SEL_EWA_SAMPLE,
    "ewa_per_arm": C.SEL_EWA_PER_ARM,
    "uniform_avg": C.SEL_UNIFORM_AVG,
    "random_member": C.SEL_RANDOM_MEMBER,
    "exp4": C.SEL_EXP4,
}
EXPLORE = {"uniform": C.EXP_UNIFORM, "igw": C.EXP_IGW}
IPW = {"none": C.IPW_NONE, "literal": C.IPW_LITERAL, "marginal": C.IPW_MARGINAL,
       "printed_drawn": C.IPW_PRINTED_DRAWN, "printed_per_model": C.IPW_PRINTED_PER_MODEL}

COMMITTEE_DEFAULTS = dict(
    hidden=None,  # default: paper committee
    lrs=None,
    loss=0,  # 0 squared error (paper), 1 cross-entropy; scalar or one value per member
    reset_period=0,  # 0 = never; scalar or one value per member
    replay_steps=0,  # extra gradient steps per round on stored examples; scalar or per member
    replay_window=100_000,  # memory length in rounds; scalar or per member
    gamma_power=0.0,  # IGW parameter at round t is gamma * t ** gamma_power
    select="exp3",
    explore="uniform",
    gamma=0.005,
    gamma_model=0.1,
    eta=0.5,
    alpha=0.0,
    ipw="literal",
    ipw_cap=1e300,
    nb3_update_all=True,
    selected_only=False,  # update only the model sampled by the joint NB2 selector
    bootstrap=False,
    init_scale=0.5,
)


@dataclass
class RunSpec:
    """One simulated run."""

    label: str  # name used in tables and figures
    kind: str  # "committee", "linear" or "banditron"
    params: dict = field(default_factory=dict)
    horizon: int = 2_500_000
    drift_period: int = 0
    env: str = "rotation"  # "rotation" (paper) or "silent", see ncb.env
    p_hit: float = 1.0
    p_miss: float = 0.0
    p_bonus: float = 1.0
    seed: int = 0
    log_every: int = 5_000


def _committee_args(params: dict):
    p = dict(COMMITTEE_DEFAULTS)
    unknown = set(params) - set(p)
    if unknown:
        raise KeyError(f"unknown committee parameters: {sorted(unknown)}")
    p.update(params)
    if p["hidden"] is None or p["lrs"] is None:
        p["hidden"], p["lrs"] = paper_committee()
    return p


def run_one(ds: BanditDataset, spec: RunSpec, *, table=None) -> dict:
    """Execute one run and return its logs as a dict of arrays."""
    if spec.env in ("C0", "C1", "C2", "C3", "C4"):
        from .stage2 import run_table
        return run_table(ds, spec)
    start = int(np.random.default_rng(10_000 + spec.seed).integers(ds.n))
    init_seed = 20_000 + spec.seed
    run_seed = 30_000 + spec.seed
    common = (ds.indptr, ds.indices, ds.values, ds.labels if table is None else table, ds.n_arms, ds.n_features,
              spec.horizon, start, spec.drift_period, ENV_NAMES[spec.env], spec.p_hit, spec.p_miss, spec.p_bonus)
    t0 = time.perf_counter()
    if spec.kind == "committee":
        p = _committee_args(spec.params)
        M = len(p["hidden"])
        selected_only = bool(p["selected_only"])
        final_log_weights = np.empty(M) if selected_only else None
        out = C.run_committee(
            *common,
            np.asarray(p["hidden"], dtype=np.int64),
            np.asarray(p["lrs"], dtype=np.float64),
            np.broadcast_to(np.asarray(p["loss"], dtype=np.int64), (M,)).copy(),
            np.broadcast_to(np.asarray(p["reset_period"], dtype=np.int64), (M,)).copy(),
            np.broadcast_to(np.asarray(p["replay_steps"], dtype=np.int64), (M,)).copy(),
            np.broadcast_to(np.asarray(p["replay_window"], dtype=np.int64), (M,)).copy(),
            init_seed,
            run_seed,
            float(p["init_scale"]),
            SELECT[p["select"]],
            EXPLORE[p["explore"]],
            float(p["gamma"]),
            float(p["gamma_power"]),
            float(p["gamma_model"]),
            float(p["eta"]),
            float(p["alpha"]),
            IPW[p["ipw"]],
            float(p["ipw_cap"]),
            bool(p["nb3_update_all"]),
            bool(p["bootstrap"]),
            spec.log_every,
            selected_only,
            final_log_weights,
        )
        res = dict(cum_reward=out[0], cum_regret=out[1], cum_explore=out[2],
                   member_hits=out[3], weight_log=out[4], sel_counts=out[5],
                   agg_sq_loss=out[6], member_sq_loss=out[7])
        if selected_only:
            res["final_log_weights"] = final_log_weights
    elif spec.kind == "linear" and spec.params.get("refresh", 1) != 1:
        from .linear_refresh import delayed_linear

        if spec.env != "rotation" or spec.p_hit != 1 or spec.p_miss != 0:
            raise ValueError("the frozen refresh sensitivity requires deterministic rotation rewards")
        p = spec.params
        if int(p["refresh"]) < 1:
            raise ValueError("refresh interval must be positive")
        rewards, _ = delayed_linear(
            ds.indptr, ds.indices, ds.values, ds.labels, ds.n_arms, ds.n_features,
            spec.horizon, start, spec.drift_period, run_seed, p["mode"] == "ts",
            p["width"], p.get("ridge", 1.), p["refresh"], spec.log_every)
        res = dict(cum_reward=rewards, cum_regret=spec.log_every * np.arange(1, len(rewards) + 1) - rewards)
    elif spec.kind == "linear":
        p = dict(mode="ucb", width=1.0, ridge=1.0)
        p.update(spec.params)
        mode = LN.LIN_UCB if p["mode"] == "ucb" else LN.LIN_TS
        out = LN.run_linear(*common, run_seed, mode, float(p["width"]), float(p["ridge"]), spec.log_every)
        res = dict(cum_reward=out[0], cum_regret=out[1], cum_explore=out[2])
    elif spec.kind == "banditron":
        p = dict(gamma=0.005)
        p.update(spec.params)
        out = LN.run_banditron(*common, run_seed, float(p["gamma"]), spec.log_every)
        res = dict(cum_reward=out[0], cum_regret=out[1], cum_explore=out[2])
    elif spec.kind == "neural_ucb":
        from . import neural_baselines as NB

        res = NB.run_neural_ucb_spec(ds, spec, start, init_seed, run_seed)
    else:
        raise KeyError(f"unknown kind {spec.kind!r}")
    res["seconds"] = np.array(time.perf_counter() - t0)
    res["start"] = np.array(start)
    return res


def run_many(ds: BanditDataset, specs: list[RunSpec], workers: int = 12, progress: bool = True) -> list[dict]:
    """Run all specs in a thread pool (results in the order of ``specs``)."""
    t0 = time.perf_counter()
    results: list = [None] * len(specs)

    def job(i):
        results[i] = run_one(ds, specs[i])
        return i

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, i in enumerate(pool.map(job, range(len(specs))), start=1):
            if progress and (done % max(1, len(specs) // 10) == 0 or done == len(specs)):
                print(f"  [{done}/{len(specs)}] {time.perf_counter() - t0:7.1f}s", flush=True)
    return results


def stack_by_label(specs: list[RunSpec], results: list[dict]) -> dict:
    """Group runs by label: ``{label: {key: array stacked over seeds}}`` (seeds in ascending order)."""
    groups: dict = {}
    for spec, res in zip(specs, results):
        groups.setdefault(spec.label, []).append((spec.seed, res))
    out = {}
    for label, items in groups.items():
        items.sort(key=lambda z: z[0])
        out[label] = {}
        for key in sorted(set().union(*(row for _, row in items))):
            available = [(seed, row[key]) for seed, row in items if key in row]
            if len(available) == len(items) and len({np.shape(value) for _, value in available}) == 1:
                out[label][key] = np.stack([value for _, value in available])
            else:
                # Imported trajectories may omit diagnostics. Event logs may be
                # ragged. Retain each available numeric array without pickle.
                for seed, value in available:
                    out[label][f"{key}@seed={seed}"] = value
        out[label]["seeds"] = np.array([s for s, _ in items])
    return out


def environment_info() -> dict:
    import numba
    import scipy

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except Exception:  # pragma: no cover
        commit = ""
    return dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                scipy=scipy.__version__, platform=platform.platform(), processor=platform.processor(),
                git_commit=commit, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def save_experiment(name: str, ds: BanditDataset, specs: list[RunSpec], results: list[dict],
                    extra: dict | None = None, results_dir: Path = RESULTS_DIR) -> Path:
    """Write ``results/<name>.npz`` (stacked logs) and ``results/<name>.json`` (configs + environment)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stacked = stack_by_label(specs, results)
    flat = {}
    for label, d in stacked.items():
        for k, v in d.items():
            flat[f"{label}||{k}"] = v
    path = results_dir / f"{name}.npz"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **flat)
    tmp.replace(path)
    seen = {}
    for s in specs:
        if s.label not in seen:
            d = asdict(s)
            d.pop("seed")
            seen[s.label] = d
    meta = dict(name=name, dataset=ds.name, n=ds.n, n_features=ds.n_features, n_arms=ds.n_arms,
                configs=seen, n_seeds={lab: int(len(v["seeds"])) for lab, v in stacked.items()},
                environment=environment_info(), extra=extra or {})
    manifest = path.with_suffix(".json")
    tmp = manifest.with_suffix(f".{os.getpid()}.json.tmp")
    with tmp.open("w") as f:
        json.dump(meta, f, indent=2)
    tmp.replace(manifest)
    return path


def load_experiment(name: str, results_dir: Path = RESULTS_DIR):
    """Inverse of :func:`save_experiment`: returns ``(stacked, meta)``."""
    z = np.load(results_dir / f"{name}.npz")
    stacked: dict = {}
    for key in z.files:
        label, k = key.split("||")
        stacked.setdefault(label, {})[k] = z[key]
    with open(results_dir / f"{name}.json") as f:
        meta = json.load(f)
    return stacked, meta

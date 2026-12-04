"""Runs: one (algorithm, setting, seed) -> results/<exp>/<label>_<setting>_s<seed>.npz."""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import copy
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from nb import algos, metrics
from nb.data.covtype import N_FEATURES, load
from nb.env import BanditEnv, seed_rngs

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
LOG_EVERY = 1000
SHORT = {"gamma_model": "gm"}
COMBINED = {"main10": ["main", "more_seeds"]}  # profiles reported together (DEVIATIONS entry 45)


def read_config(name):
    with open(CONFIGS / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def merge(base, overrides):
    """Copy of `base` with the nested `overrides` applied."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        nested = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = merge(out[key], value) if nested else value
    return out


def play(env, algo, log_every=LOG_EVERY):
    """The bandit loop. Returns per-block correct counts, wall-clock seconds, and algorithm stats."""
    n_blocks = env.T // log_every
    correct = np.zeros(n_blocks, dtype=np.int32)
    seconds = np.zeros(n_blocks)
    stats = {}
    block_stats = getattr(algo, "block_stats", dict)
    for b in range(n_blocks):
        start = time.perf_counter()
        total = 0.0
        for t in range(b * log_every, (b + 1) * log_every):
            x = env.context(t)
            arm = algo.act(x)
            reward = env.reward(t, arm)
            algo.update(x, arm, reward)
            total += reward
        correct[b] = total
        seconds[b] = time.perf_counter() - start
        for key, value in block_stats().items():
            stats.setdefault(key, np.full(n_blocks, np.nan))[b] = value
    return correct, seconds, stats


def result_path(exp, label, setting, seed):
    return RESULTS / exp / f"{label}_{setting}_s{seed}.npz"


def make_job(exp, label, algo, setting, drift_every, seed, T, hp, params=None, drift=None):
    """`drift` holds BanditEnv's drift options other than drift_every (kind, transition); empty for the shift."""
    return {"exp": exp, "label": label, "algo": algo, "setting": setting, "drift_every": drift_every,
            "seed": seed, "T": T, "hp": hp, "params": params or {}, "drift": drift or {},
            "out": str(result_path(exp, label, setting, seed))}


def run_one(job):
    """Run one job unless its result file exists; the file is written atomically."""
    out = Path(job["out"])
    if out.exists():
        return out
    if job["T"] % LOG_EVERY:
        raise ValueError(f"T must be a multiple of {LOG_EVERY}")
    env = BanditEnv(*load(), seed=job["seed"], T=job["T"], drift_every=job["drift_every"], **job["drift"])
    _, rng = seed_rngs(job["seed"])
    algo = algos.make(job["algo"], job["hp"], rng, env.n_arms, N_FEATURES)
    correct, seconds, stats = play(env, algo)
    meta = {k: job[k] for k in ("exp", "label", "algo", "setting", "drift_every", "seed", "T", "params", "hp")}
    if job["drift"]:
        meta["drift"] = job["drift"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, correct=correct, seconds=seconds, meta=json.dumps(meta), **stats)
    os.replace(tmp, out)
    return out


def is_stale(job):
    """True if the finished result of `job` was produced with different hyperparameters, a different drift, a different horizon, or a different seed."""
    _, meta = load_result(job["out"])
    if (meta["drift_every"], meta.get("drift", {})) != (job["drift_every"], job["drift"]):
        return True
    if meta["T"] != job["T"] or meta["seed"] != job["seed"]:
        return True
    return algos.hyperparameters(job["algo"], meta["hp"]) != algos.hyperparameters(job["algo"], job["hp"])


def run_jobs(jobs, workers):
    """Run the unfinished jobs in parallel worker processes; refuse to reuse stale results."""
    load()
    stale = [j["out"] for j in jobs if Path(j["out"]).exists() and is_stale(j)]
    if stale:
        raise SystemExit("these results were produced with other hyperparameters or drift; delete them to rerun:\n  "
                         + "\n  ".join(str(Path(s).relative_to(ROOT)) for s in stale))
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} runs already done; running {len(todo)} "
          f"on {workers} workers", flush=True)
    if not todo:
        return
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, j): j for j in todo}
        for i, future in enumerate(as_completed(futures), 1):
            out = future.result()
            print(f"  [{i}/{len(todo)}] {out.relative_to(ROOT)}  ({time.perf_counter() - start:.0f} s)",
                  flush=True)


def load_result(path):
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        return arrays, json.loads(str(z["meta"]))


def collect(exp):
    """{(label, setting): {seed: arrays}} over every result file of one experiment."""
    out = {}
    for path in sorted((RESULTS / exp).glob("*.npz")):
        arrays, meta = load_result(path)
        out.setdefault((meta["label"], meta["setting"]), {})[meta["seed"]] = arrays
    return out


def combined_config(name):
    """The config of a profile, or of a combination in COMBINED: its first profile's, with the seeds of all."""
    names = COMBINED.get(name, [name])
    cfg = dict(read_config(names[0]))
    cfg["seeds"] = list(dict.fromkeys(seed for n in names for seed in read_config(n)["seeds"]))
    return cfg


def collect_all(exps):
    """collect() merged over several experiments; a (label, setting) found in more than one gets all their seeds."""
    runs = {}
    for exp in exps:
        for key, by_seed in collect(exp).items():
            runs.setdefault(key, {}).update(by_seed)
    return runs


def view(name):
    """(combined_config(name), collect_all() over the result directories of its profiles)."""
    return combined_config(name), collect_all(COMBINED.get(name, [name]))


def tuning_label(algo, params):
    return algo + "".join(f"-{SHORT.get(k, k)}{v:g}" for k, v in params.items())


def slug(name):
    """File-name form of an algorithm name, e.g. NB3-clip+C1 -> nb3clip_c1."""
    return name.lower().replace("-", "").replace("+", "_")


def tuning_jobs(base):
    """Every grid point of every tuning stage in configs/base.yaml, on each of the stage's seeds."""
    jobs = []
    for stage, spec in base["tuning"].items():
        for algo, grid in spec["grids"].items():
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid, values))
                label = tuning_label(algo, params)
                hp = merge(base, {algos.SECTION[algo]: params})
                for seed in spec["seeds"]:
                    jobs.append(make_job("tuning", label, algo, spec["setting"], spec["drift_every"],
                                         seed, spec["T"], hp, {"stage": stage, **params}))
    return jobs


def tuning_metrics(stage, job):
    correct = load_result(job["out"])[0]["correct"]
    if stage == "prefix":
        return {"regret": metrics.window_regret(correct, 0, job["T"])}
    return metrics.drift_tuning_summary(correct, drift=job["drift_every"])


def tuning_selection(base):
    """Each stage's selection rule applied to results/tuning/, on every metric averaged over the stage's seeds.

    Returns {algo: (selected params, {label: {"mean": metrics, "per_seed": {seed: metrics}}})}, leaving out
    algorithms whose tuning runs are not all finished. A recovery that is inf on any seed makes the mean inf.
    """
    groups = {}
    for job in tuning_jobs(base):
        groups.setdefault((job["params"]["stage"], job["algo"]), {}).setdefault(job["label"], []).append(job)
    selection = {}
    for (stage, algo), by_label in groups.items():
        if not all(Path(job["out"]).exists() for jobs in by_label.values() for job in jobs):
            continue
        summary = {}
        for label, jobs in by_label.items():
            per_seed = {job["seed"]: tuning_metrics(stage, job) for job in jobs}
            keys = next(iter(per_seed.values()))
            mean = {k: float(np.mean([m[k] for m in per_seed.values()])) for k in keys}
            summary[label] = {"mean": mean, "per_seed": per_seed}
        means = {label: s["mean"] for label, s in summary.items()}
        if stage == "prefix":
            chosen = metrics.select_prefix_config({label: m["regret"] for label, m in means.items()})
        else:
            chosen = metrics.select_drift_config(means)
        params = by_label[chosen][0]["params"]
        selection[algo] = ({k: v for k, v in params.items() if k != "stage"}, summary)
    return selection


def profile_jobs(profile, base):
    """The runs of configs/<profile>.yaml and of the profiles it includes."""
    cfg = read_config(profile)
    jobs = []
    for name in algos.expand(cfg["algos"], base):
        for (setting, drift_every), seed in itertools.product(cfg["settings"].items(), cfg["seeds"]):
            jobs.append(make_job(profile, name, name, setting, drift_every, seed, cfg["T"], base,
                                 drift=cfg.get("drift", {}).get(setting)))
    for included in cfg["include"]:
        jobs += profile_jobs(included, base)
    return jobs

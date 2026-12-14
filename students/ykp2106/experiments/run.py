"""Single-run CLI: python experiments/run.py --env covertype --algo nb1 --seed 0 --T 2000 --param hidden=5 --param lr=0.1"""
import argparse
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.algorithms.registry import make_policy  # noqa: E402
from src.envs.covertype import DRIFT_PERIOD, CovertypeData, load_covertype, make_stream  # noqa: E402
from src.results_io import git_info, save_run  # noqa: E402
from src.simulate import make_rngs, run_policy  # noqa: E402


@dataclass(frozen=True)
class RunSpec:
    env: str
    algo: str
    seed: int
    T: int
    hparams: dict
    drift_period: int = DRIFT_PERIOD


def execute_run(spec: RunSpec, results_dir: Path, data: CovertypeData | None = None) -> dict:
    """Run one (env, algo, seed), save npz + json, return the meta dict."""
    if data is None:
        data = load_covertype()
    env_rng, pol_rng = make_rngs(spec.seed)
    stream = make_stream(spec.env, data, env_rng, drift_period=spec.drift_period)
    policy = make_policy(spec.algo, stream.dim, stream.n_actions, pol_rng, **spec.hparams)
    result = run_policy(policy, stream, spec.T)
    git = git_info()
    meta = {
        "env": spec.env, "algo": spec.algo, "seed": spec.seed, "T": spec.T,
        "hparams": spec.hparams, "drift_period": spec.drift_period,
        "start_index": int(stream.start),
        "git_commit": git["commit"], "git_dirty": git["dirty"],
        "runtime_s": result.seconds, "us_per_step": result.seconds / spec.T * 1e6,
        "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_run(results_dir, spec.env, spec.algo, spec.seed, result, meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True, choices=["covertype", "covertype_drift"])
    p.add_argument("--algo", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--T", type=int, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--param", action="append", default=[], metavar="K=V")
    p.add_argument("--drift-period", type=int, default=DRIFT_PERIOD)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    a = p.parse_args(argv)
    hparams: dict = {}
    if a.config is not None:
        hparams.update(yaml.safe_load(a.config.read_text())["algos"][a.algo])
    for kv in a.param:
        k, v = kv.split("=", 1)
        hparams[k] = yaml.safe_load(v)
    meta = execute_run(RunSpec(a.env, a.algo, a.seed, a.T, hparams, a.drift_period), a.results_dir)
    print(f"{a.env}/{a.algo}/seed_{a.seed}: {meta['runtime_s']:.1f}s, {meta['us_per_step']:.1f} us/step")


if __name__ == "__main__":
    main()

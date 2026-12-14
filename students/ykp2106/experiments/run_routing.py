"""Single routing run: python experiments/run_routing.py --method ca_nb2 --algo ca_nb2 --seed 0 --budget 0.5 \\
    --param controller=budget --param eta=0.01 [--T 2000] [--stream iid] [--results-dir results/routing]

Results: <results_dir>/<stream>/<method>/<b0.50|nobudget>/seed_<n>.npz|json (PLAN task 10).
"""
import argparse
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.algorithms.extension.registry import make_routing_policy  # noqa: E402
from src.envs.routerbench import budget_target, make_routing_stream  # noqa: E402
from src.envs.routerbench_select import CHOSEN_TRIO  # noqa: E402
from src.results_io import git_info, load_arrays, save_arrays  # noqa: E402
from src.simulate import make_rngs  # noqa: E402
from src.simulate_routing import run_routing  # noqa: E402


@dataclass(frozen=True)
class RoutingSpec:
    stream: str
    method: str          # result label (e.g. "ca_nb2_fixed_0.5")
    algo: str            # registry name (e.g. "ca_nb2")
    seed: int
    budget_q: float | None
    hparams: dict
    features: str = "embed+cat"
    T: int | None = None  # None = the whole stream (one pass)
    arms: tuple[str, ...] = field(default=CHOSEN_TRIO)


class RoutingInputs:
    """Data and features, loaded once (per worker) and reused across runs."""

    def __init__(self, data=None, features: dict | None = None) -> None:
        self._data = data
        self._features = dict(features or {})

    @property
    def data(self):
        if self._data is None:
            from src.envs.routerbench_data import load_routerbench
            self._data = load_routerbench()
        return self._data

    def features(self, kind: str):
        if kind not in self._features:
            from src.envs.routerbench_features import build_features
            self._features[kind] = build_features(self.data, kind)
        return self._features[kind]

    def stream(self, spec: RoutingSpec):
        return make_routing_stream(spec.stream, self.data, self.features(spec.features), tuple(spec.arms),
                                   make_rngs(spec.seed)[0])

    def budget(self, spec: RoutingSpec) -> float | None:
        """B for the spec's budget quantile (None for budget-free runs); independent of the seed."""
        if spec.budget_q is None:
            return None
        return budget_target(self.stream(spec), float(spec.budget_q))


def budget_label(q: float | None) -> str:
    return "nobudget" if q is None else f"b{float(q):.2f}"


def routing_paths(results_dir: Path, spec: RoutingSpec) -> tuple[Path, Path]:
    base = Path(results_dir) / spec.stream / spec.method / budget_label(spec.budget_q)
    return base / f"seed_{spec.seed}.npz", base / f"seed_{spec.seed}.json"


def routing_run_exists(results_dir: Path, spec: RoutingSpec) -> bool:
    return routing_paths(results_dir, spec)[1].exists()


def routing_stale_fields(results_dir: Path, spec: RoutingSpec, B: float | None) -> list[str]:
    """Mismatches between the saved meta and the spec (T, hparams, arms, B, algo, features, controller
    units); [] = matches. A budget-controlled run must have fed its controller cost / cost_scale (X6)."""
    try:
        meta = json.loads(routing_paths(results_dir, spec)[1].read_text())
    except (OSError, ValueError):
        return ["meta unreadable"]
    out = []
    if meta.get("T") != spec.T:
        out.append(f"T={meta.get('T')}")
    if meta.get("hparams") != json.loads(json.dumps(spec.hparams)):
        out.append(f"hparams={meta.get('hparams')}")
    if meta.get("algo") != spec.algo:
        out.append(f"algo={meta.get('algo')}")
    if meta.get("features") != spec.features:
        out.append(f"features={meta.get('features')}")
    if sorted(meta.get("arms") or []) != sorted(spec.arms):
        out.append(f"arms={meta.get('arms')}")
    if spec.hparams.get("controller") == "budget":
        bs, cs = meta.get("budget_scale"), meta.get("cost_scale")
        if bs is None or cs is None or not math.isclose(bs, cs, rel_tol=1e-12):
            out.append(f"budget_scale={bs}")
    saved_b = meta.get("B")
    if (saved_b is None) != (B is None) or (B is not None and not math.isclose(saved_b, B, rel_tol=1e-9)):
        out.append(f"B={saved_b}")
    return out


def load_routing_run(results_dir: Path, spec: RoutingSpec) -> tuple[dict, dict]:
    return load_arrays(*routing_paths(results_dir, spec))


def execute_routing_run(spec: RoutingSpec, results_dir: Path, cache: RoutingInputs | None = None) -> dict:
    """Run one spec and save npz + json; a finished run whose meta matches the spec is skipped."""
    cache = RoutingInputs() if cache is None else cache
    B = cache.budget(spec)
    npz, js = routing_paths(results_dir, spec)
    if js.exists() and not routing_stale_fields(results_dir, spec, B):
        return json.loads(js.read_text())
    stream = cache.stream(spec)
    _, pol_rng = make_rngs(spec.seed)
    policy = make_routing_policy(spec.algo, stream.dim, stream.n_actions, pol_rng, B,
                                 cost_scale=stream.cost_scale, **spec.hparams)
    result = run_routing(policy, stream, spec.T)
    n = len(result.correct)
    ctrl = spec.hparams.get("controller")
    git = git_info()
    meta = {
        "stream": spec.stream, "method": spec.method, "algo": spec.algo, "seed": spec.seed,
        "budget_q": spec.budget_q, "hparams": spec.hparams, "features": spec.features, "T": spec.T,
        "n_steps": n, "arms": list(stream.arms), "B": B, "cost_scale": stream.cost_scale,
        "budget_scale": getattr(policy, "budget_scale", None),
        "controller": ctrl,
        "lambda_max": float(policy.controller.lambda_max) if ctrl == "budget" else None,
        "git_commit": git["commit"], "git_dirty": git["dirty"],
        "runtime_s": result.seconds, "us_per_step": result.seconds / max(n, 1) * 1e6,
        "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    arrays = {k: getattr(result, k) for k in
              ("correct", "cost", "cost_norm", "actions", "lam", "oracle_correct", "oracle_cost_norm")}
    arrays["order"] = np.asarray(stream.order[:n], dtype=np.int32)
    arrays["seconds"] = np.float64(result.seconds)
    save_arrays(npz, js, arrays, meta)
    return json.loads(json.dumps(meta))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True)
    p.add_argument("--algo", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=float, default=None, help="budget quantile q (omit for budget-free)")
    p.add_argument("--stream", default="iid", choices=["iid", "shift"])
    p.add_argument("--features", default="embed+cat", choices=["embed+cat", "cat"])
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--param", action="append", default=[], metavar="K=V")
    p.add_argument("--results-dir", type=Path, default=Path("results/routing"))
    a = p.parse_args(argv)
    hp = {}
    for kv in a.param:
        k, v = kv.split("=", 1)
        hp[k] = yaml.safe_load(v)
    spec = RoutingSpec(a.stream, a.method, a.algo, a.seed, a.budget, hp, a.features, a.T)
    meta = execute_routing_run(spec, a.results_dir)
    print(f"{a.stream}/{a.method}/{budget_label(a.budget)}/seed_{a.seed}: {meta['runtime_s']:.1f}s, "
          f"{meta['us_per_step']:.1f} us/step")


if __name__ == "__main__":
    main()

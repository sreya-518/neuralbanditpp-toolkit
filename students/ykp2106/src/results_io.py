"""Atomic save/load of run results: results/<env>/<algo>/seed_<n>.{npz,json}."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from src.simulate import RunResult

REPO_ROOT = Path(__file__).resolve().parents[1]


def result_paths(results_dir: Path, env: str, algo: str, seed: int) -> tuple[Path, Path]:
    base = Path(results_dir) / env / algo
    return base / f"seed_{seed}.npz", base / f"seed_{seed}.json"


def save_run(results_dir: Path, env: str, algo: str, seed: int, result: RunResult, meta: dict) -> None:
    """Write npz then json, each via a .tmp file and os.replace; json last marks completion."""
    npz, js = result_paths(results_dir, env, algo, seed)
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz_tmp, js_tmp = npz.with_name(npz.name + ".tmp"), js.with_name(js.name + ".tmp")
    with open(npz_tmp, "wb") as f:
        np.savez(f, rewards=result.rewards, actions=result.actions, seconds=np.float64(result.seconds))
    os.replace(npz_tmp, npz)
    js_tmp.write_text(json.dumps(meta, indent=2))
    os.replace(js_tmp, js)


def run_exists(results_dir: Path, env: str, algo: str, seed: int) -> bool:
    return result_paths(results_dir, env, algo, seed)[1].exists()


def stale_fields(results_dir: Path, spec) -> list[str]:
    """Mismatches between the saved meta and `spec` (T, drift_period, hparams), e.g. ["T=100000"].

    Empty list = the run on disk matches. An unreadable meta counts as stale ("meta unreadable").
    """
    try:
        meta = json.loads(result_paths(results_dir, spec.env, spec.algo, spec.seed)[1].read_text())
    except (OSError, ValueError):
        return ["meta unreadable"]
    out = []
    if meta.get("T") != spec.T:
        out.append(f"T={meta.get('T')}")
    if meta.get("drift_period") != spec.drift_period:
        out.append(f"drift_period={meta.get('drift_period')}")
    if meta.get("hparams") != json.loads(json.dumps(spec.hparams)):
        out.append(f"hparams={meta.get('hparams')}")
    return out


def run_matches(results_dir: Path, spec) -> bool:
    """True iff a finished run exists on disk and its meta equals the spec."""
    return run_exists(results_dir, spec.env, spec.algo, spec.seed) and not stale_fields(results_dir, spec)


def load_run(results_dir: Path, env: str, algo: str, seed: int) -> tuple[RunResult, dict]:
    npz, js = result_paths(results_dir, env, algo, seed)
    with np.load(npz) as z:
        result = RunResult(z["rewards"], z["actions"], float(z["seconds"]))
    return result, json.loads(js.read_text())


def git_info() -> dict:
    """Current commit and dirty flag (read-only git queries)."""
    try:
        kw = {"capture_output": True, "text": True, "check": True, "cwd": REPO_ROOT}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **kw).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], **kw).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": True}
    return {"commit": commit, "dirty": dirty}


def save_arrays(npz: Path, js: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    """Generic atomic save: npz of named arrays, then the json meta last (marks completion)."""
    npz, js = Path(npz), Path(js)
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz_tmp, js_tmp = npz.with_name(npz.name + ".tmp"), js.with_name(js.name + ".tmp")
    with open(npz_tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(npz_tmp, npz)
    js_tmp.write_text(json.dumps(meta, indent=2))
    os.replace(js_tmp, js)


def load_arrays(npz: Path, js: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Inverse of `save_arrays`: (name -> array, meta)."""
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(Path(js).read_text())

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.algorithms.registry import make_policy
from src.envs.covertype import make_stream
from src.results_io import load_run, result_paths, run_exists, save_run
from src.simulate import RunResult, make_rngs, run_policy

ROOT = Path(__file__).resolve().parents[1]
META_KEYS = {
    "env", "algo", "seed", "T", "hparams", "drift_period", "start_index", "git_commit", "git_dirty",
    "runtime_s", "us_per_step", "python", "numpy", "numba", "created_utc",
}


def _run(tiny):
    env_rng, pol_rng = make_rngs(3)
    stream = make_stream("covertype", tiny, env_rng)
    pol = make_policy("nb1", stream.dim, stream.n_actions, pol_rng, hidden=5, lr=0.1)
    return run_policy(pol, stream, 500)


def test_run_policy_shapes_and_determinism(tiny):
    a, b = _run(tiny), _run(tiny)
    assert a.rewards.dtype == np.uint8 and a.actions.dtype == np.int8 and a.rewards.shape == (500,)
    assert np.array_equal(a.rewards, b.rewards) and np.array_equal(a.actions, b.actions)


def test_make_rngs_env_stream_independent_of_algo():
    assert np.array_equal(make_rngs(7)[0].random(5), make_rngs(7)[0].random(5))


def test_save_run_is_atomic_and_skippable(tmp_path):
    """Review Focus 4"""
    npz, js = result_paths(tmp_path, "covertype", "nb1", 0)
    npz.parent.mkdir(parents=True)
    (npz.parent / "seed_0.npz.tmp").write_bytes(b"partial")
    assert not run_exists(tmp_path, "covertype", "nb1", 0)
    res = RunResult(np.array([1, 0, 1], np.uint8), np.array([0, 2, 1], np.int8), 1.5)
    save_run(tmp_path, "covertype", "nb1", 0, res, {"seed": 0})
    assert run_exists(tmp_path, "covertype", "nb1", 0)
    assert not list(tmp_path.rglob("*.tmp"))
    got, meta = load_run(tmp_path, "covertype", "nb1", 0)
    assert np.array_equal(got.rewards, res.rewards) and np.array_equal(got.actions, res.actions)
    assert got.seconds == 1.5 and meta == {"seed": 0}


@pytest.mark.data
def test_cli_writes_results_with_meta(tmp_path, covertype_data):
    subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "run.py"), "--env", "covertype", "--algo", "nb1",
         "--seed", "0", "--T", "2000", "--param", "hidden=5", "--param", "lr=0.1", "--results-dir", str(tmp_path)],
        check=True, cwd=ROOT, capture_output=True,
    )
    npz, js = result_paths(tmp_path, "covertype", "nb1", 0)
    with np.load(npz) as z:
        assert z["rewards"].shape == (2000,)
    meta = json.loads(js.read_text())
    assert META_KEYS <= set(meta) and re.fullmatch(r"[0-9a-f]{40}", meta["git_commit"])
    assert meta["hparams"] == {"hidden": 5, "lr": 0.1}


def test_make_policy_unknown_or_missing_hparam_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        make_policy("nope", 94, 7, rng, hidden=5, lr=0.1)
    with pytest.raises(ValueError):
        make_policy("nb1", 94, 7, rng, hidden=5)


def test_select_best_max_mean_ties_to_smaller():
    from experiments.tune_baselines import select_best

    assert select_best({0.1: [5, 7], 0.5: [6, 6], 1.0: [1, 2]}) == 0.1
    assert select_best({0.5: [6, 6], 0.1: [6, 6]}) == 0.1


def test_tuning_seeds_disjoint_from_study_seeds():
    from experiments.tune_baselines import TUNING_SEEDS

    assert not set(TUNING_SEEDS) & set(range(10))


def test_smoke_plan_uses_separate_results_dir():
    """Review Focus 4 & 5"""
    import yaml
    from experiments.launch_reproduction import plan_runs
    cfg = yaml.safe_load(Path("experiments/configs/reproduction.yaml").read_text())
    d, specs = plan_runs(cfg, smoke=True)
    assert d == Path("results/smoke") and {s.T for s in specs} == {20_000} and {s.drift_period for s in specs} == {5_000}
    d, specs = plan_runs(cfg, smoke=False)
    assert d == Path("results") and len(specs) == 2 * 6 * len(cfg["seeds"]) and specs[0].algo == "nb2"


def test_git_info_independent_of_cwd(tmp_path, monkeypatch):
    from src.results_io import git_info
    monkeypatch.chdir(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", git_info()["commit"])


def test_progress_line_format():
    from experiments.launch_reproduction import progress_line
    s = progress_line(37, 120, "covertype_drift", "nb3", 4, 151.2, 0.712)
    assert s == "[ 37/120] covertype_drift  nb3        seed 4   done in 151.2s  last-100k acc 0.712"
    assert progress_line(12, 120, "covertype", "nb2", 3) == "[ 12/120] covertype        nb2        seed 3   skipped (exists)"


def _launch_cfg(tmp_path, T, algos):
    import yaml
    cfg = {"T": T, "seeds": [0, 1], "envs": ["covertype"], "drift_period": 100, "algos": algos,
           "smoke": {"T": T, "seeds": [0, 1], "drift_period": 100, "results_dir": str(tmp_path / "res")}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.data
def test_launcher_survives_a_failed_run(tmp_path, capsys, covertype_data):
    from experiments.launch_reproduction import main
    cfg = _launch_cfg(tmp_path, 300, {"random": {}, "bogus_algo": {}})
    rc = main(["--config", str(cfg), "--smoke", "--workers", "2"])
    out = capsys.readouterr().out
    assert rc == 1 and out.count("FAILED (") >= 2 and "run(s) FAILED" in out
    assert run_exists(tmp_path / "res", "covertype", "random", 0) and run_exists(tmp_path / "res", "covertype", "random", 1)
    assert out.count("done in") == 2


@pytest.mark.data
def test_launcher_reruns_stale_run(tmp_path, capsys, covertype_data):
    from experiments.launch_reproduction import main
    algos = {"random": {}}
    assert main(["--config", str(_launch_cfg(tmp_path, 200, algos)), "--smoke", "--workers", "2"]) == 0
    capsys.readouterr()
    assert main(["--config", str(_launch_cfg(tmp_path, 200, algos)), "--smoke", "--workers", "2"]) == 0
    assert capsys.readouterr().out.count("skipped (exists)") == 2
    assert main(["--config", str(_launch_cfg(tmp_path, 300, algos)), "--smoke", "--workers", "2"]) == 0
    out = capsys.readouterr().out
    assert out.count("rerun (stale: T=200)") == 2
    assert load_run(tmp_path / "res", "covertype", "random", 0)[0].rewards.shape == (300,)

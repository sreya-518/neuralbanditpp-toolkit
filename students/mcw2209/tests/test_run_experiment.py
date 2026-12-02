import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from run import dotted_to_nested, parse_sets
from scripts.run_experiment import ROOT, expand

EXP_DIR = ROOT / "configs" / "experiments"


def test_parse_sets_and_nesting():
    s = parse_sets(["params.net.norm=none", "env.drift_every=500000", "params.lr=[0.1, 1]", "x=null"])
    assert s == {"params.net.norm": "none", "env.drift_every": 500000, "params.lr": [0.1, 1], "x": None}
    assert dotted_to_nested({"a.b.c": 1, "a.d": 2}) == {"a": {"b": {"c": 1}, "d": 2}}


def test_expand_settings_seeds_and_grid():
    spec = {
        "experiment": "e", "seeds": 2, "settings": ["stationary", "drift"], "drift_every": 100,
        "runs": [
            {"name": "a", "config": "configs/nb2.yaml"},
            {"name": "g_{params.hidden}_{params.lr}", "config": "configs/nb1pp.yaml",
             "grid": {"params.hidden": [1, 5], "params.lr": [0.1]}, "seeds": [7], "settings": ["stationary"]},
        ],
    }
    jobs = expand(spec)
    names = sorted({j.name for j in jobs})
    assert names == ["a", "a_drift", "g_1_0.1", "g_5_0.1"]
    assert sorted(j.seed for j in jobs if j.name == "a") == [0, 1]
    drift = [j for j in jobs if j.name == "a_drift"][0]
    assert drift.sets["env.drift_every"] == 100
    g = [j for j in jobs if j.name == "g_5_0.1"][0]
    assert g.seed == 7 and g.sets == {"params.hidden": 5, "params.lr": 0.1}
    cfg = g.resolved()
    assert cfg["params"]["hidden"] == 5 and cfg["name"] == "e/g_5_0.1"


def test_duplicate_runs_rejected():
    spec = {"experiment": "e", "runs": [{"name": "a", "config": "configs/nb2.yaml"}] * 2}
    with pytest.raises(ValueError):
        expand(spec)


@pytest.mark.parametrize("path", sorted(EXP_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_experiment_files_resolve_to_valid_bandits(path):
    from bandits import make_bandit

    jobs = expand(yaml.safe_load(path.read_text()))
    assert jobs
    seen = set()
    for j in jobs:
        if j.name in seen:
            continue
        seen.add(j.name)
        cfg = j.resolved()
        make_bandit(cfg["algorithm"], 94, 7, np.random.default_rng(0), **cfg["params"])
        if j.name.endswith("_drift"):
            assert cfg["env"]["drift_every"] == 500_000


@pytest.mark.skipif(not (ROOT / "data/processed/covertype_94.npz").exists(), reason="processed data not built")
def test_runner_end_to_end_and_resume(tmp_path):
    spec = {"experiment": "t", "seeds": 2, "settings": ["stationary", "drift"], "drift_every": 1000,
            "runs": [{"name": "nb3", "config": "configs/nb3.yaml", "set": {"params.hidden": [1, 2], "params.lr": [0.1]}}]}
    f = tmp_path / "exp.yaml"
    f.write_text(yaml.safe_dump(spec))
    cmd = [sys.executable, str(ROOT / "scripts/run_experiment.py"), str(f), "--out", str(tmp_path / "res"),
           "--horizon", "2500", "--workers", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "res" / "t" / "nb3_drift"
    rec = json.loads((d / "1.json").read_text())
    assert rec["config"]["env"]["drift_every"] == 1000 and rec["config"]["params"]["hidden"] == [1, 2]
    z = np.load(d / "1.npz")
    assert z["rewards"].shape == (2500,) and z["arms"].max() < 7
    assert z["nb3_played"].shape == (3, 7, 2)  # log steps 1000, 2000, 2500
    assert z["nb3_played"][-1].sum() == 2500
    assert (d / "0_state.pkl").exists() and not (d / "1_state.pkl").exists()
    # rerun: everything is skipped
    r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert "0 to run" in r2.stdout

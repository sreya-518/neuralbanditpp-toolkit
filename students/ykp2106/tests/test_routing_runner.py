"""Routing runner, metrics, result files and tuning criterion (PLAN task 10, EXTENSION X17-X20)."""
import json

import numpy as np
import pytest

from src.algorithms.extension.oracle import oracle_choice
from src.algorithms.extension.registry import make_routing_policy
from src.envs import routerbench as rb
from src.envs.routerbench_data import RouterBenchData
from src.envs.routerbench_features import RoutingFeatures
from src.routing_metrics import (
    accuracy, budget_spent_pct, lam_at_cap_pct, mean_cost, rolling_accuracy, scalarized_regret,
)
from src.simulate import make_rngs
from src.simulate_routing import RoutingResult, run_routing

N = 120
MODELS = ("big", "small", "mid")  # dataset order is not cost order


def _data() -> RouterBenchData:
    rng = np.random.default_rng(11)
    cat = np.repeat(np.arange(3), [50, 40, 30]).astype(np.int16)
    correct = (rng.random((N, 3)) < np.array([0.8, 0.3, 0.6])).astype(np.uint8)
    cost = rng.random((N, 3)) * np.array([10.0, 1.0, 3.0]) + 0.1
    return RouterBenchData(sample_ids=tuple(map(str, range(N))), prompts=tuple(f"p{i}" for i in range(N)),
                           category=cat, category_names=("a", "b", "c"), models=MODELS,
                           correct=correct, cost=cost)


def _feats() -> RoutingFeatures:
    rng = np.random.default_rng(5)
    D = 15
    active = np.stack([np.sort(rng.choice(D, 3, replace=False)) for _ in range(N)]).astype(np.int32)
    X = np.zeros((N, D), dtype=np.uint8)
    np.put_along_axis(X, active.astype(np.int64), 1, axis=1)
    return RoutingFeatures(X=X, active=active, dim=D, kind="embed+cat")


def _stream(seed: int = 0):
    return rb.make_routing_stream("iid", _data(), _feats(), MODELS, make_rngs(seed)[0])


class _Recorder4:
    """An original-style policy: 4-argument update, no `uses_cost`."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def select(self, active, x):
        return 1

    def update(self, active, x, action, reward):
        self.calls.append((action, reward))


class _Recorder5(_Recorder4):
    uses_cost = True

    def update(self, active, x, action, reward, cost):
        self.calls.append((action, reward, cost))


# ---------------------------------------------------------------- run_routing
def test_run_routing_shapes_dtypes_and_full_pass():
    s = _stream()
    pol = make_routing_policy("ca_nb2", s.dim, s.n_actions, make_rngs(0)[1], rb.budget_target(s, 0.5),
                              cost_scale=s.cost_scale, controller="budget", eta=0.01)
    r = run_routing(pol, s)
    assert isinstance(r, RoutingResult)
    for name, dt in (("correct", np.uint8), ("cost", np.float64), ("cost_norm", np.float64),
                     ("actions", np.int8), ("lam", np.float32), ("oracle_correct", np.uint8),
                     ("oracle_cost_norm", np.float64)):
        arr = getattr(r, name)
        assert arr.dtype == dt and arr.shape == (N,), name
    assert r.seconds >= 0
    assert np.allclose(r.cost_norm, r.cost / s.cost_scale)
    for t in (0, 50, N - 1):
        a = int(r.actions[t])
        assert r.correct[t] == s.reward(t, a) and r.cost[t] == s.cost(t, a)
    assert np.isfinite(r.lam).all() and (r.lam >= 0).all() and (r.lam <= 2.0 + 1e-6).all()
    assert run_routing(make_routing_policy("random", s.dim, 3, make_rngs(0)[1], None), _stream(), T=40) \
        .correct.shape == (40,)


def test_run_routing_lam_is_nan_without_controller_and_constant_when_fixed():
    s = _stream()
    r = run_routing(make_routing_policy("nb2", s.dim, 3, make_rngs(0)[1], None), s, T=30)
    assert np.isnan(r.lam).all()
    r = run_routing(make_routing_policy("ca_nb2", s.dim, 3, make_rngs(0)[1], None, controller="fixed", lam=0.5),
                    _stream(), T=30)
    assert np.allclose(r.lam, 0.5)


def test_run_routing_update_arity():
    """Original policies get update(active, x, a, y); cost-aware ones also get the raw cost."""
    s = _stream()
    p4, p5 = _Recorder4(), _Recorder5()
    run_routing(p4, s, T=10)
    run_routing(p5, s, T=10)
    assert len(p4.calls) == 10 and all(len(c) == 2 for c in p4.calls)
    assert len(p5.calls) == 10 and all(len(c) == 3 for c in p5.calls)
    assert [c[2] for c in p5.calls] == [s.cost(t, 1) for t in range(10)]


def test_run_routing_oracle_columns_match_oracle_choice():
    s = _stream()
    r = run_routing(_Recorder4(), s)
    for t in range(N):
        k = oracle_choice(s.correct_all(t), s.cost_all(t))
        assert r.oracle_correct[t] == s.correct_all(t)[k]
        assert r.oracle_cost_norm[t] == pytest.approx(s.cost_all(t)[k] / s.cost_scale)


# ---------------------------------------------------------------- metrics
def test_routing_metrics_hand_built():
    c = np.array([1, 0, 1, 1], np.uint8)
    cn = np.array([0.2, 0.4, 0.1, 0.3])
    assert accuracy(c) == pytest.approx(0.75)
    assert mean_cost(cn) == pytest.approx(0.25)
    assert budget_spent_pct(np.array([0.2, 0.4]), 0.3) == pytest.approx(100.0)
    assert np.allclose(rolling_accuracy(c, window=2), [1.0, 0.5, 0.5, 1.0])
    oc = np.array([1, 1, 1, 0], np.uint8)
    ocn = np.array([0.1, 0.1, 0.1, 0.05])
    # per step (y* - c*) - (y - c): (0.9-0.8), (0.9-(-0.4)), (0.9-0.9), (-0.05-0.7)
    assert np.allclose(scalarized_regret(c, cn, oc, ocn), np.cumsum([0.1, 1.3, 0.0, -0.75]))
    # lam_eval = 2: (1-.2)-(1-.4)=0.2, (1-.2)-(0-.8)=1.6, (1-.2)-(1-.2)=0, (0-.1)-(1-.6)=-0.5
    assert np.allclose(scalarized_regret(c, cn, oc, ocn, lam_eval=2.0), np.cumsum([0.2, 1.6, 0.0, -0.5]))
    lam = np.array([0.0, 2.0, 1.9999999999, 1.5], np.float32)
    assert lam_at_cap_pct(lam, 2.0) == pytest.approx(50.0)


# ---------------------------------------------------------------- execute_routing_run
def _inputs():
    from experiments.run_routing import RoutingInputs
    return RoutingInputs(data=_data(), features={"embed+cat": _feats()})


def _spec(method="ca_nb2", algo="ca_nb2", seed=0, q=0.5, hp=None, T=None):
    from experiments.run_routing import RoutingSpec
    hp = {"controller": "budget", "eta": 0.01, "lambda_max": 2.0} if hp is None else hp
    return RoutingSpec(stream="iid", method=method, algo=algo, seed=seed, budget_q=q, hparams=hp,
                       T=T, arms=MODELS)


ROUTING_META_KEYS = {
    "stream", "method", "algo", "seed", "budget_q", "hparams", "features", "T", "n_steps", "arms",
    "B", "cost_scale", "budget_scale", "controller", "lambda_max", "git_commit", "git_dirty", "runtime_s",
    "us_per_step", "python", "numpy", "numba", "created_utc",
}


def test_execute_routing_run_writes_npz_json_and_skips(tmp_path):
    from experiments.run_routing import execute_routing_run, routing_paths, routing_stale_fields
    spec = _spec()
    meta = execute_routing_run(spec, tmp_path, _inputs())
    npz, js = routing_paths(tmp_path, spec)
    assert npz == tmp_path / "iid" / "ca_nb2" / "b0.50" / "seed_0.npz" and js.exists()
    saved = json.loads(js.read_text())
    assert ROUTING_META_KEYS <= set(saved) and saved == json.loads(json.dumps(meta))
    assert saved["arms"] == ["small", "mid", "big"] and saved["n_steps"] == N
    assert saved["B"] == pytest.approx(rb.budget_target(_stream(), 0.5))
    assert saved["controller"] == "budget" and saved["lambda_max"] == 2.0
    assert saved["budget_scale"] == pytest.approx(saved["cost_scale"])
    with np.load(npz) as z:
        for k in ("correct", "cost", "cost_norm", "actions", "lam", "oracle_correct", "oracle_cost_norm", "order"):
            assert z[k].shape == (N,), k
    assert not list(tmp_path.rglob("*.tmp"))
    assert routing_stale_fields(tmp_path, spec, saved["B"]) == []
    mtime = js.stat().st_mtime_ns
    again = execute_routing_run(spec, tmp_path, _inputs())  # finished + matching -> skipped
    assert js.stat().st_mtime_ns == mtime and again["created_utc"] == saved["created_utc"]
    other = _spec(hp={"controller": "budget", "eta": 0.1, "lambda_max": 2.0})
    assert routing_stale_fields(tmp_path, other, saved["B"]) == [f"hparams={saved['hparams']}"]
    assert routing_stale_fields(tmp_path, spec, saved["B"] + 0.1) != []
    execute_routing_run(other, tmp_path, _inputs())  # stale -> rerun and overwrite
    assert json.loads(js.read_text())["hparams"]["eta"] == 0.1


def test_execute_routing_run_nobudget_path(tmp_path):
    from experiments.run_routing import execute_routing_run, routing_paths
    spec = _spec(method="nb2", algo="nb2", q=None, hp={}, T=50)
    meta = execute_routing_run(spec, tmp_path, _inputs())
    assert routing_paths(tmp_path, spec)[0] == tmp_path / "iid" / "nb2" / "nobudget" / "seed_0.npz"
    assert meta["B"] is None and meta["controller"] is None and meta["lambda_max"] is None
    assert meta["budget_scale"] is None
    assert meta["n_steps"] == 50 and meta["T"] == 50


def test_X9_same_prompt_order_across_methods(tmp_path):
    """EXTENSION X9 — two methods at one seed see the same prompt order (saved `order`)"""
    from experiments.run_routing import execute_routing_run, load_routing_run
    a, b = _spec(), _spec(method="random", algo="random", q=None, hp={})
    execute_routing_run(a, tmp_path, _inputs())
    execute_routing_run(b, tmp_path, _inputs())
    ra, rb_ = load_routing_run(tmp_path, a)[0], load_routing_run(tmp_path, b)[0]
    assert np.array_equal(ra["order"], rb_["order"])
    assert np.array_equal(ra["oracle_correct"], rb_["oracle_correct"])
    c = _spec(seed=1)
    execute_routing_run(c, tmp_path, _inputs())
    assert not np.array_equal(load_routing_run(tmp_path, c)[0]["order"], ra["order"])


# ---------------------------------------------------------------- planning (launcher)
def test_plan_routing_runs_merges_controller_only_into_budget_methods():
    from experiments.launch_extension import plan_routing_runs
    cfg = {
        "arms": list(MODELS), "seeds": [0, 1], "streams": ["iid"], "budgets": [0.25, 0.5],
        "controller": {"eta": 0.01, "lambda_max": 2.0},
        "methods": {"random": {"algo": "random"},
                    "fix": {"algo": "ca_nb2", "controller": "fixed", "lam": 0.5},
                    "ca_lin": {"algo": "ca_linucb", "controller": "budget", "alpha": 0.1}},
        "smoke": {"seeds": [0], "T": 20, "results_dir": "results/smoke_routing"},
    }
    rd, specs = plan_routing_runs(cfg, smoke=False)
    assert str(rd) == "results/routing"
    by = {(s.method, s.budget_q, s.seed): s for s in specs}
    assert len(specs) == 2 * (1 + 1 + 2)
    assert by[("random", None, 0)].hparams == {}
    assert by[("fix", None, 1)].hparams == {"controller": "fixed", "lam": 0.5}
    assert by[("ca_lin", 0.25, 0)].hparams == {"controller": "budget", "alpha": 0.1, "eta": 0.01,
                                                "lambda_max": 2.0}
    assert all(s.T is None and s.arms == MODELS for s in specs)
    assert [s.method for s in specs][-2:] == ["random", "random"]  # slowest first: learners before random
    rd, specs = plan_routing_runs(cfg, smoke=True)
    assert str(rd) == "results/smoke_routing" and all(s.T == 20 and s.seed == 0 for s in specs)


# ---------------------------------------------------------------- tuning criterion
def test_X17_select_best_setting_prefers_on_budget():
    """EXTENSION X17 — inside 100 ± 5 % spend wins over higher accuracy outside; ties -> smaller value"""
    from experiments.tune_extension import select_best_setting
    rows = {0.001: {"accuracy": 0.90, "spend_pct": 130.0},
            0.01: {"accuracy": 0.80, "spend_pct": 104.0},
            0.1: {"accuracy": 0.79, "spend_pct": 99.0}}
    assert select_best_setting(rows) == 0.01
    rows[0.1]["accuracy"] = 0.80  # tie in accuracy -> smaller value
    assert select_best_setting(rows) == 0.01
    none_inside = {0.05: {"accuracy": 0.9, "spend_pct": 120.0},
                   0.1: {"accuracy": 0.7, "spend_pct": 93.0},
                   0.5: {"accuracy": 0.8, "spend_pct": 108.0}}
    assert select_best_setting(none_inside) == 0.1  # closest spend (7 pts off), accuracy ignored
    none_inside[0.5]["spend_pct"] = 107.0  # equal distance -> smaller value
    assert select_best_setting(none_inside) == 0.1
    assert select_best_setting({0.2: {"accuracy": 0.5, "spend_pct": 105.0}}) == 0.2  # boundary counts


def test_X19_scalarized_regret_default_lam_eval_is_1():
    """EXTENSION X19 — scalarized regret vs Oracle uses lambda_eval = 1 by default and in the summary"""
    import inspect

    from experiments.summarize_extension import LAM_EVAL
    assert inspect.signature(scalarized_regret).parameters["lam_eval"].default == 1.0 and LAM_EVAL == 1.0


def _fake_stats(seed, acc, cost, lam_cap=None, order="o"):
    return {"seed": seed, "accuracy": acc, "mean_cost": cost, "regret_T": 10.0 * seed, "lam_at_cap_pct": lam_cap,
            "oracle_accuracy": 0.9, "oracle_mean_cost": 0.1, "order_sha": f"{order}{seed}"}


def test_X18_X20_summary_tables():
    """EXTENSION X20 — mean ± 95% CI over seeds; budget-free rows repeat in every budget table with that
    table's B; Oracle row; same-order check. EXTENSION X18 — λ at cap only for budget-controlled methods"""
    from experiments.summarize_extension import build_tables
    stats = {("iid", "nb2", None): [_fake_stats(0, 0.6, 0.5), _fake_stats(1, 0.8, 0.5)],
             ("iid", "fix", None): [_fake_stats(0, 0.6, 0.2), _fake_stats(1, 0.6, 0.2)],
             ("iid", "ca", 0.25): [_fake_stats(0, 0.7, 0.25, 50.0), _fake_stats(1, 0.7, 0.25, 0.0)],
             ("iid", "ca", 0.5): [_fake_stats(0, 0.7, 0.5, 10.0)]}
    B = {("iid", 0.25): 0.25, ("iid", 0.5): 0.5}
    res = build_tables(stats, ["nb2", "fix", "ca"], {"ca"}, ["iid"], [0.25, 0.5], B)
    t25, t50 = res["tables"]["iid"]["b0.25"]["rows"], res["tables"]["iid"]["b0.50"]["rows"]
    assert t25["nb2"]["accuracy_pct"]["mean"] == pytest.approx(70.0) and t25["nb2"]["accuracy_pct"]["ci"] > 0
    assert t25["nb2"]["budget_pct"]["mean"] == pytest.approx(200.0)
    assert t50["nb2"]["budget_pct"]["mean"] == pytest.approx(100.0)
    assert t25["ca"]["lam_at_cap_pct"] == pytest.approx(25.0) and t50["ca"]["seeds"] == 1
    assert t25["fix"]["lam_at_cap_pct"] is None and t25["nb2"]["lam_at_cap_pct"] is None
    assert t25["oracle"]["accuracy_pct"]["mean"] == pytest.approx(90.0) and t25["oracle"]["seeds"] == 2
    assert t25["oracle"]["budget_pct"]["mean"] == pytest.approx(40.0)
    assert t25["oracle"]["regret_T"]["mean"] == 0.0
    assert res["same_order_within_seed"]
    stats[("iid", "fix", None)][0]["order_sha"] = "different"
    assert not build_tables(stats, ["nb2", "fix", "ca"], {"ca"}, ["iid"], [0.25, 0.5], B)["same_order_within_seed"]


def test_X19_gain_over_cost_matched_mix_and_caveats():
    """EXTENSION X19 — budget-controlled rows get accuracy minus the always_mid/always_exp linear interpolation
    at the method's own cost (per-seed); the report warns that λ_eval = 1 regret rewards spending less"""
    from experiments.summarize_extension import build_tables, render
    stats = {("iid", "always_mid", None): [_fake_stats(0, 0.60, 0.4), _fake_stats(1, 0.60, 0.4)],
             ("iid", "always_exp", None): [_fake_stats(0, 0.80, 1.0), _fake_stats(1, 0.80, 1.0)],
             ("iid", "ca", 0.5): [_fake_stats(0, 0.72, 0.7), _fake_stats(1, 0.72, 0.7)],
             ("iid", "nb2", None): [_fake_stats(0, 0.7, 0.7)]}
    B = {("iid", 0.5): 0.7}
    res = build_tables(stats, ["always_mid", "always_exp", "ca", "nb2"], {"ca"}, ["iid"], [0.5], B)
    rows = res["tables"]["iid"]["b0.50"]["rows"]
    assert rows["ca"]["gain_pts"]["mean"] == pytest.approx(100 * (0.72 - 0.70))  # 0.6 + 0.5 * 0.2 = 0.70
    assert rows["nb2"]["gain_pts"] is None and rows["oracle"]["gain_pts"] is None and rows["always_mid"]["gain_pts"] is None
    text = render(res, {"arms": list(MODELS), "smoke": {"seeds": [0]}, "seeds": [0, 1]}, False, 2, [], None)
    assert "Gain over a cost-matched mix (pts)" in text and "rewards spending less" in text
    assert "cost reference" in text


def test_stale_arms_or_B_or_controller_units_trigger_rerun(tmp_path):
    from experiments.run_routing import execute_routing_run, routing_paths
    spec = _spec(T=30)
    js = routing_paths(tmp_path, spec)[1]
    first = execute_routing_run(spec, tmp_path, _inputs())
    for key, bad in (("arms", ["x", "y", "z"]), ("B", first["B"] + 0.05), ("budget_scale", None)):
        meta = json.loads(js.read_text())
        meta[key] = bad
        meta["created_utc"] = "tampered"
        js.write_text(json.dumps(meta))
        again = execute_routing_run(spec, tmp_path, _inputs())
        assert again["created_utc"] != "tampered" and again[key] == first[key], key


def _launch_cfg(tmp_path):
    import yaml
    cfg = {"arms": list(MODELS), "seeds": [0], "streams": ["iid"], "budgets": [0.5],
           "controller": {"eta": 0.1, "lambda_max": 2.0}, "T": 20, "results_dir": str(tmp_path / "res"),
           "methods": {"random": {"algo": "random"}, "nb2": {"algo": "nb2"},
                       "ca_nb2": {"algo": "ca_nb2", "controller": "budget"}},
           "smoke": {"seeds": [0], "T": 20, "results_dir": str(tmp_path / "smoke")}}
    p = tmp_path / "ext.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_launcher_exits_nonzero_when_a_run_fails(tmp_path, monkeypatch, capsys):
    import experiments.run_routing as rr
    from experiments.launch_extension import main
    monkeypatch.delenv("SMOKE", raising=False)
    cfg = _launch_cfg(tmp_path)
    real = rr.execute_routing_run

    def flaky(spec, results_dir, cache=None):
        if spec.method == "nb2":
            raise RuntimeError("boom")
        return real(spec, results_dir, cache)

    monkeypatch.setattr(rr, "execute_routing_run", flaky)
    assert main(["--config", str(cfg), "--workers", "0"], inputs=_inputs()) == 1
    out = capsys.readouterr().out
    assert "FAILED (RuntimeError: boom)" in out and "1 run(s) FAILED" in out
    assert (tmp_path / "res" / "iid" / "random" / "nobudget" / "seed_0.json").exists()  # others still ran
    assert (tmp_path / "res" / "iid" / "ca_nb2" / "b0.50" / "seed_0.json").exists()
    monkeypatch.setattr(rr, "execute_routing_run", real)
    assert main(["--config", str(cfg), "--workers", "0"], inputs=_inputs()) == 0
    assert "3 runs, 1 to do" in capsys.readouterr().out


# ---------------------------------------------------------------- ablations and the shift stream (task 11)
ABL_YAML = "experiments/configs/extension_ablations.yaml"


def _abl_cfg():
    import yaml
    return yaml.safe_load(open(ABL_YAML).read())


def test_X22_ablation_plan_expands_variants():
    """EXTENSION X22 — the ablation config expands to the listed variants (labels, features, hparams) at
    iid q = 0.5 and to every main method on the shift stream at all three budgets"""
    from experiments.launch_extension import plan_routing_runs
    rd, specs = plan_routing_runs(_abl_cfg(), smoke=False)
    assert str(rd) == "results/routing_ablations"
    iid = [s for s in specs if s.stream == "iid"]
    assert {s.method for s in iid} == {"eta_small", "eta_large", "single_nb1", "cat_only", "gamma_0.05",
                                       "exp3_correctness", "controller_off_fair"}
    assert {s.budget_q for s in iid if s.method != "controller_off_fair"} == {0.5}
    assert {s.budget_q for s in iid if s.method == "controller_off_fair"} == {None}  # budget-free (nobudget)
    assert {s.seed for s in iid} == set(range(20)) and len(iid) == 140
    one = {s.method: s for s in iid if s.seed == 0}
    base = {"controller": "budget", "eta": 0.01, "lambda_max": 2.0}
    assert one["eta_small"].algo == "ca_nb2" and one["eta_small"].hparams == {**base, "eta": 0.001}
    assert one["eta_large"].hparams == {**base, "eta": 0.1}
    assert one["single_nb1"].algo == "ca_nb1" and one["single_nb1"].hparams == {**base, "hidden": 25, "lr": 0.1}
    assert one["cat_only"].algo == "ca_nb2" and one["cat_only"].features == "cat"
    assert one["cat_only"].hparams == base  # `features` is a spec field, not a policy hparam
    assert one["gamma_0.05"].hparams == {**base, "gamma": 0.05}
    assert one["exp3_correctness"].hparams == {**base, "exp3_reward": "correctness"}
    assert one["controller_off_fair"].algo == "ca_nb2"  # global controller block is not merged into fixed methods
    assert one["controller_off_fair"].hparams == {"controller": "fixed", "lam": 0.25, "lambda_max": 2.0}
    assert all(s.features == "embed+cat" for s in iid if s.method != "cat_only")
    assert all(s.T is None for s in specs)
    shift = [s for s in specs if s.stream == "shift"]
    main = __import__("yaml").safe_load(open("experiments/configs/extension.yaml").read())
    assert {s.method for s in shift} == set(main["methods"])
    n_budget = sum(m.get("controller") == "budget" for m in main["methods"].values())
    assert len(shift) == 20 * (len(main["methods"]) - n_budget + 3 * n_budget)
    assert {s.budget_q for s in shift if s.method == "ca_nb2"} == {0.25, 0.5, 0.75}
    assert {s.budget_q for s in shift if s.method == "random"} == {None}
    ca = next(s for s in shift if s.method == "ca_linucb")
    assert ca.hparams == {"controller": "budget", "alpha": 0.05, "eta": 0.01, "lambda_max": 2.0}
    assert len(specs) == 140 + len(shift)


def test_X22_ablation_eta_values_bracket_the_tuned_eta():
    """EXTENSION X22 — eta_small / eta_large are one grid step (x0.1 / x10) around the tuned eta of the main
    study, and the ablation default controller is the main study's"""
    import yaml
    main = yaml.safe_load(open("experiments/configs/extension.yaml").read())
    cfg = _abl_cfg()
    eta = main["controller"]["eta"]
    assert cfg["controller"] == main["controller"]
    assert cfg["methods"]["eta_small"]["eta"] == pytest.approx(eta / 10)
    assert cfg["methods"]["eta_large"]["eta"] == pytest.approx(eta * 10)


def test_X21_single_nb1_is_mid_grid_and_buildable():
    """EXTENSION X21 — the single-model ablation is ca_nb1 with hidden 25, lr 0.1 (a mid-grid model of
    the NB2 committee grid), not a tuned model"""
    from src.algorithms.extension.registry import make_routing_policy as mk
    from src.algorithms.original.nb2 import MODEL_GRID
    m = _abl_cfg()["methods"]["single_nb1"]
    assert (m["algo"], m["hidden"], m["lr"]) == ("ca_nb1", 25, 0.1) and (25, 0.1) in MODEL_GRID
    pol = mk("ca_nb1", 15, 3, make_rngs(0)[1], 0.5, cost_scale=1.0, controller="budget", eta=0.01,
             hidden=m["hidden"], lr=m["lr"])
    assert pol.base == "nb1"


def _plan_cfg(tmp_path, methods=None):
    import yaml
    main = tmp_path / "main.yaml"
    main.write_text(yaml.safe_dump({
        "arms": list(MODELS), "seeds": [0], "streams": ["iid"], "budgets": [0.5],
        "controller": {"eta": 0.02, "lambda_max": 2.0}, "results_dir": str(tmp_path / "main_res"),
        "methods": {"random": {"algo": "random"}, "ca_nb2": {"algo": "ca_nb2", "controller": "budget"}},
        "smoke": {"seeds": [0], "T": 20, "results_dir": str(tmp_path / "main_smoke")}}))
    return {"arms": list(MODELS), "seeds": [0, 1], "streams": ["iid"], "budgets": [0.5],
            "controller": {"eta": 0.02, "lambda_max": 2.0}, "results_dir": str(tmp_path / "abl"),
            "main_config": str(main), "main_results_dir": str(tmp_path / "main_res"),
            "methods": methods or {"ca_nb2": {"algo": "ca_nb2", "controller": "budget"},
                                   "eta_small": {"algo": "ca_nb2", "controller": "budget", "eta": 0.002}},
            "shift": {"streams": ["shift"], "budgets": [0.25, 0.75], "methods": "main"},
            "smoke": {"seeds": [0], "T": 20, "results_dir": str(tmp_path / "abl_smoke"),
                      "main_results_dir": str(tmp_path / "main_smoke")}}


def test_X22_plan_never_reruns_labels_present_in_main_results(tmp_path):
    """EXTENSION X22 — a label whose results already exist in the main study (same stream) is not planned
    again; shift runs are planned because the main results hold no shift stream"""
    from experiments.launch_extension import plan_routing_runs
    cfg = _plan_cfg(tmp_path)
    _, specs = plan_routing_runs(cfg, smoke=False)
    assert {(s.stream, s.method) for s in specs if s.stream == "iid"} == {("iid", "ca_nb2"), ("iid", "eta_small")}
    (tmp_path / "main_res" / "iid" / "ca_nb2" / "b0.50").mkdir(parents=True)
    _, specs = plan_routing_runs(cfg, smoke=False)
    assert {(s.stream, s.method) for s in specs if s.stream == "iid"} == {("iid", "eta_small")}
    sh = [s for s in specs if s.stream == "shift"]  # main methods, main controller block (eta 0.02)
    assert {(s.method, s.budget_q) for s in sh} == {("random", None), ("ca_nb2", 0.25), ("ca_nb2", 0.75)}
    assert next(s for s in sh if s.method == "ca_nb2").hparams == {"controller": "budget", "eta": 0.02,
                                                                    "lambda_max": 2.0}
    # smoke mode checks the smoke main dir, not the full one
    _, specs = plan_routing_runs(cfg, smoke=True)
    assert ("iid", "ca_nb2") in {(s.stream, s.method) for s in specs}
    (tmp_path / "main_smoke" / "iid" / "ca_nb2").mkdir(parents=True)
    _, specs = plan_routing_runs(cfg, smoke=True)
    assert ("iid", "ca_nb2") not in {(s.stream, s.method) for s in specs}


def test_X22_method_features_override_is_a_spec_field(tmp_path):
    """EXTENSION X22 — a method-level `features` key sets RoutingSpec.features and is not a policy hparam"""
    from experiments.launch_extension import plan_routing_runs
    cfg = _plan_cfg(tmp_path, {"cat_only": {"algo": "ca_nb2", "controller": "budget", "features": "cat"}})
    _, specs = plan_routing_runs(cfg, smoke=False)
    s = next(s for s in specs if s.method == "cat_only")
    assert s.features == "cat" and s.hparams == {"controller": "budget", "eta": 0.02, "lambda_max": 2.0}


def test_X22_ablation_table_deltas_from_synthetic_results():
    """EXTENSION X22 — ablation table: accuracy ± CI, paired delta accuracy vs default (points), % of budget
    and delta spend (points) from synthetic per-seed stats"""
    from experiments.summarize_extension import build_ablation_table
    runs = {"default": [_fake_stats(0, 0.70, 0.50), _fake_stats(1, 0.72, 0.50)],
            "eta_small": [_fake_stats(0, 0.71, 0.45), _fake_stats(1, 0.75, 0.45)],
            "single_nb1": [_fake_stats(0, 0.60, 0.50)],
            "missing": []}
    rows = build_ablation_table(runs, "default", 0.5)
    by = {r["variant"]: r for r in rows}
    assert [r["variant"] for r in rows] == ["default", "eta_small", "single_nb1", "missing"]
    assert by["default"]["accuracy_pct"]["mean"] == pytest.approx(71.0)
    assert by["default"]["delta_acc"]["mean"] == pytest.approx(0.0)
    assert by["default"]["delta_spend"]["mean"] == pytest.approx(0.0)
    assert by["eta_small"]["delta_acc"]["mean"] == pytest.approx(((71 - 70) + (75 - 72)) / 2)  # paired by seed
    assert by["eta_small"]["delta_acc"]["ci"] is not None
    assert by["eta_small"]["budget_pct"]["mean"] == pytest.approx(90.0)
    assert by["eta_small"]["delta_spend"]["mean"] == pytest.approx(-10.0)
    assert by["single_nb1"]["delta_acc"]["mean"] == pytest.approx(60 - 70)  # only seed 0 in common
    assert by["missing"]["seeds"] == 0 and by["missing"]["delta_acc"]["mean"] is None


def test_X22_controller_on_off_matches_by_spend():
    """EXTENSION X22 — each fixed-lambda run is paired with the budget-controlled run whose budget is
    closest to the fixed run's spend (equal-spend comparison)"""
    from experiments.summarize_extension import match_controller_off
    fixed = {"ca_nb2_fixed_0.25": [_fake_stats(0, 0.74, 0.26), _fake_stats(1, 0.74, 0.26)],
             "ca_nb2_fixed_1.0": [_fake_stats(0, 0.66, 0.075)]}
    on = {0.25: [_fake_stats(0, 0.72, 0.262)], 0.5: [_fake_stats(0, 0.77, 0.50)], 0.75: [_fake_stats(0, 0.81, 0.75)]}
    B = {0.25: 0.2605, 0.5: 0.507, 0.75: 0.7535}
    rows = match_controller_off(fixed, on, B)
    assert [r["fixed"] for r in rows] == ["ca_nb2_fixed_0.25", "ca_nb2_fixed_1.0"]
    assert rows[0]["q"] == 0.25 and rows[1]["q"] == 0.25  # 0.075 is nearest to B(0.25)
    assert rows[0]["fixed_cost"]["mean"] == pytest.approx(0.26) and rows[0]["on_cost"]["mean"] == pytest.approx(0.262)
    assert rows[0]["delta_acc"]["mean"] == pytest.approx(100 * (0.72 - 0.74))  # paired by seed (seed 0 only)
    assert rows[0]["spend_gap_pct"] == pytest.approx(100 * (0.262 - 0.26) / 0.26)


def test_X22_shift_window_stats():
    """EXTENSION X22 — accuracy and spend before/after the shift midpoint (windows of w steps, halves),
    rolling-accuracy dip/recovery; runs shorter than the midpoint give None"""
    from experiments.summarize_extension import shift_window_stats
    n, mid, w = 40, 20, 10
    correct = np.concatenate([np.ones(mid), np.zeros(5), np.ones(15)]).astype(np.uint8)
    cost = np.concatenate([np.full(mid, 0.2), np.full(n - mid, 0.6)])
    s = shift_window_stats(correct, cost, mid, window=w, roll=5)
    assert s["acc_pre"] == pytest.approx(1.0) and s["acc_post"] == pytest.approx(0.5)
    assert s["cost_half1"] == pytest.approx(0.2) and s["cost_half2"] == pytest.approx(0.6)
    assert s["cost_pre"] == pytest.approx(0.2) and s["cost_post"] == pytest.approx(0.6)
    assert s["roll_min_post"] == pytest.approx(0.0) and s["roll_end_post"] == pytest.approx(1.0)
    assert shift_window_stats(correct[:15], cost[:15], mid, window=w, roll=5) is None


def test_X22_ablation_summary_renders_sections():
    """EXTENSION X22 — the ablation report has the ablation table with delta columns, the controller on/off
    table and a shift section; missing rows print `missing`"""
    from experiments.summarize_extension import render_ablations
    runs = {"default": [_fake_stats(0, 0.70, 0.50), _fake_stats(1, 0.72, 0.50)], "eta_small": []}
    fixed = {"ca_nb2_fixed_0.25": [_fake_stats(0, 0.74, 0.26)]}
    on = {0.25: [_fake_stats(0, 0.72, 0.262)], 0.5: [], 0.75: []}
    text = render_ablations({"ablation": runs, "fixed": fixed, "on": on, "B_main": {0.25: 0.2605, 0.5: 0.5, 0.75: 0.75},
                             "B_ablation": 0.5, "shift_windows": {}, "shift": None, "default": "default"},
                            {"arms": list(MODELS), "smoke": {"seeds": [0]}, "seeds": [0, 1]}, smoke=False, missing=[])
    assert "Ablations (iid, q = 0.5)" in text and "Δ accuracy vs default (pts)" in text and "Δ spend (pts)" in text
    assert "Controller on/off (closest spend)" in text and "within ±5%" in text and "cost references" in text and "ca_nb2_fixed_0.25" in text and "missing" in text
    assert "Same prompt order within a seed (ablation and main-study runs used here): n/a" in text
    assert "rewards spending less" in text and "cost reference" in text


def test_X22_ablation_prompt_order_check():
    """EXTENSION X22 — ablation report checks `order_sha` per seed across all runs it compares, and prints
    yes / NO per section"""
    from experiments.summarize_extension import render_ablations, same_order
    a = [_fake_stats(0, 0.7, 0.5), _fake_stats(1, 0.7, 0.5)]
    b = [_fake_stats(0, 0.6, 0.4), _fake_stats(1, 0.6, 0.4)]
    assert same_order([a, b]) and same_order([])
    b[1]["order_sha"] = "other"
    assert not same_order([a, b])
    cfg = {"arms": list(MODELS), "smoke": {"seeds": [0]}, "seeds": [0, 1]}
    base = {"ablation": {"default": a}, "fixed": {}, "on": {}, "B_main": {}, "B_ablation": 0.5,
            "shift_windows": {}, "default": "default"}
    assert "within a seed (ablation and main-study runs used here): yes" in render_ablations(
        {**base, "order_ok_iid": True}, cfg, False, [])
    assert "used here): NO" in render_ablations({**base, "order_ok_iid": False}, cfg, False, [])


def test_X11_config_arms_equal_chosen_trio():
    """EXTENSION X11 — `arms` in extension.yaml and extension_ablations.yaml equal CHOSEN_TRIO (cheap -> expensive)"""
    import yaml
    from src.envs.routerbench_select import CHOSEN_TRIO
    for path in ("experiments/configs/extension.yaml", ABL_YAML):
        assert tuple(yaml.safe_load(open(path).read())["arms"]) == tuple(CHOSEN_TRIO), path

"""Verify metrics, disjoint LinUCB, and the common online experiment loop.

All tests use synthetic inputs in memory; no downloads, prepared-data files,
experiment outputs, plotting, or model checkpoints are needed.
"""

from copy import deepcopy
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from configs.stationary import CONFIG
from neuralbandit.algorithms.linucb import LinUCB
from neuralbandit.evaluation.metrics import MetricsTracker, aggregate_curves, evaluate_rewards
import neuralbandit.runner as runner


@pytest.fixture
def small_config():
    config = deepcopy(CONFIG)
    config["data"].update(context_dim=4, n_actions=2)
    config["nb1"].update(hidden_width=2, learning_rate=.01)
    config["committee"].update(hidden_widths=[1, 2], learning_rates=[.01])
    config["experiment"].update(rounds=7, seeds=[2, 3])
    config["evaluation"].update(log_interval=2, tail_window=3)
    return config


@pytest.fixture
def samples():
    return np.eye(4, dtype=np.uint8), np.array([1, 2, 1, 2])


def test_metrics_match_hand_calculated_reward_sequence(small_config):
    tracker = MetricsTracker(config=small_config)
    rewards = [1, 0, 1, 1, 0]
    expected_regrets = [0, 1, 1, 1, 2]
    expected_tails = [1, .5, 2/3, 2/3, 2/3]
    for index, reward in enumerate(rewards):
        point = tracker.record(reward)
        summary = tracker.summary()
        assert summary["oracle_regret"] == expected_regrets[index]
        assert summary["tail_accuracy"] == pytest.approx(expected_tails[index])
        assert summary["tail_window_actual"] == min(index + 1, 3)
        assert (point is not None) == ((index + 1) % 2 == 0)
    summary = tracker.finalize()
    assert summary["rounds"] == 5
    assert summary["cumulative_reward"] == 3
    assert summary["cumulative_accuracy"] == .6
    assert summary["oracle_regret"] == 2
    assert summary["tail_window_complete"]
    curve = tracker.curve
    assert [p["round"] for p in curve] == [2, 4, 5]
    assert [p["interval_rounds"] for p in curve] == [2, 2, 1]
    assert [p["interval_accuracy"] for p in curve] == [.5, 1., 0.]
    assert [p["cumulative_reward"] for p in curve] == [1, 3, 3]
    assert [p["oracle_regret"] for p in curve] == [1, 1, 2]
    assert evaluate_rewards(rewards, config=small_config) == {"summary": summary, "curve": curve}


def test_short_and_empty_runs_do_not_claim_full_tail_windows():
    short = evaluate_rewards([1, 0, 1])
    summary = short["summary"]
    assert summary["tail_window_requested"] == 100_000
    assert summary["tail_window_actual"] == 3
    assert not summary["tail_window_complete"]
    assert summary["tail_accuracy"] == pytest.approx(2/3)
    assert short["curve"][0]["interval_rounds"] == 3
    empty = evaluate_rewards([])
    assert empty["curve"] == []
    assert empty["summary"]["rounds"] == 0
    assert empty["summary"]["oracle_regret"] == 0
    assert empty["summary"]["cumulative_accuracy"] is None
    assert empty["summary"]["tail_accuracy"] is None


def test_finalize_is_idempotent_and_curve_copies_are_independent(small_config):
    tracker = MetricsTracker(config=small_config)
    tracker.record(1)
    tracker.record(0)
    summary = tracker.finalize()
    assert len(tracker.curve) == 1  # Do not duplicate a full checkpoint.
    assert tracker.finalize() == summary
    exposed = tracker.curve
    exposed[0]["cumulative_reward"] = 99
    assert tracker.curve[0]["cumulative_reward"] == 1
    with pytest.raises(RuntimeError):
        tracker.record(1)


@pytest.mark.parametrize("reward", [-1, .5, 2, np.nan, np.inf])
def test_metrics_reject_invalid_rewards_without_changing_state(small_config, reward):
    tracker = MetricsTracker(config=small_config)
    before = tracker.summary()
    with pytest.raises(ValueError):
        tracker.record(reward)
    assert tracker.summary() == before
    assert tracker.curve == []


@pytest.mark.parametrize("field,value", [("log_interval", 0), ("tail_window", -1), ("regret_reference", "offline")])
def test_metrics_reject_unsupported_settings(small_config, field, value):
    small_config["evaluation"][field] = value
    with pytest.raises(ValueError):
        MetricsTracker(config=small_config)


def test_cross_seed_means_sample_std_and_sem_match_hand_calculation(small_config):
    first = evaluate_rewards([1, 0, 1, 1, 0], config=small_config)["curve"]
    second = evaluate_rewards([0, 0, 0, 0, 0], config=small_config)["curve"]
    curve = aggregate_curves([first, second])
    last = curve[-1]
    assert last["seed_count"] == 2
    assert last["cumulative_reward_mean"] == 1.5
    assert last["oracle_regret_mean"] == 3.5
    assert last["cumulative_accuracy_mean"] == .3
    assert last["cumulative_reward_std"] == pytest.approx(3 / math.sqrt(2))
    assert last["cumulative_reward_sem"] == pytest.approx(1.5)
    assert aggregate_curves([first])[-1]["cumulative_reward_std"] == 0
    assert aggregate_curves([[], []]) == []


@pytest.mark.parametrize("mismatch", ["length", "round", "window", "reference"])
def test_cross_seed_aggregation_rejects_unaligned_curves(small_config, mismatch):
    first = evaluate_rewards([1, 0, 1], config=small_config)["curve"]
    second = deepcopy(first)
    if mismatch == "length":
        second.pop()
    elif mismatch == "round":
        second[-1]["round"] += 1
    elif mismatch == "window":
        second[-1]["tail_window_actual"] -= 1
    else:
        second[-1]["regret_reference"] = "offline"
    with pytest.raises(ValueError):
        aggregate_curves([first, second])


def test_linucb_hand_calculated_scores_and_selected_only_updates(small_config):
    small_config["data"]["context_dim"] = 2
    agent = LinUCB(config=small_config)
    context = np.array([1., 0.])
    decision = agent.select_action(context)
    assert decision.action == 0
    assert decision.predicted_rewards == (0., 0.)
    assert decision.confidence_bonuses == (1., 1.)
    agent.update(context, decision, 1)
    np.testing.assert_array_equal(agent.A[0], np.diag([2., 1.]))
    np.testing.assert_array_equal(agent.A_inv[0], np.diag([.5, 1.]))
    np.testing.assert_array_equal(agent.b[0], [1., 0.])
    np.testing.assert_array_equal(agent.A[1], np.eye(2))
    np.testing.assert_array_equal(agent.b[1], [0., 0.])
    decision = agent.select_action(context)
    assert decision.scores == pytest.approx((.5 + math.sqrt(.5), 1.))
    assert decision.action == 0
    before_b = agent.b
    agent.update(context, decision, 0)
    np.testing.assert_array_equal(agent.b, before_b)
    np.testing.assert_array_equal(agent.A[0], np.diag([3., 1.]))
    np.testing.assert_allclose(agent.A_inv[0], np.diag([1/3, 1.]))


def test_linucb_rank_one_updates_match_independent_direct_solves(small_config):
    small_config["linucb"].update(alpha=.7, regularization=2.5)
    agent = LinUCB(config=small_config)
    rng = np.random.default_rng(23)
    for t in range(50):
        context = rng.normal(size=4)
        matrices, vectors = agent.A, agent.b
        expected = []
        for matrix, vector in zip(matrices, vectors):
            theta = np.linalg.solve(matrix, vector)
            variance = context @ np.linalg.solve(matrix, context)
            expected.append(theta @ context + .7 * math.sqrt(variance))
        decision = agent.select_action(context)
        np.testing.assert_allclose(decision.scores, expected, rtol=1e-10, atol=1e-10)
        assert decision.action == int(np.argmax(expected))
        agent.update(context, decision, t % 2)
        np.testing.assert_allclose(agent.A_inv, np.linalg.inv(agent.A), rtol=1e-10, atol=1e-10)


def test_linucb_protocol_and_rejected_updates_preserve_statistics(small_config):
    agent = LinUCB(config=small_config)
    context = np.ones(4)
    decision = agent.select_action(context)
    before = (agent.A, agent.A_inv, agent.b)
    with pytest.raises(RuntimeError):
        agent.select_action(context)
    with pytest.raises(ValueError):
        agent.update(np.zeros(4), decision, 1)
    for reward in (7, np.nan):
        with pytest.raises(ValueError):
            agent.update(context, decision, reward)
    for actual, expected in zip((agent.A, agent.A_inv, agent.b), before):
        np.testing.assert_array_equal(actual, expected)
    agent.update(context, decision, 1)
    with pytest.raises(RuntimeError):
        agent.update(context, decision, 1)


def test_runner_preserves_exact_online_order_and_binary_feedback(small_config, samples, monkeypatch):
    contexts, labels = samples
    small_config["environment"].update(
        shuffle=False, random_start=False, mode="abrupt_drift", drift_interval=3, drift_step=1
    )
    events = []
    observed_rewards = []
    environment_type, metrics_type = runner.ClassificationStream, runner.MetricsTracker

    class ObservedEnvironment(environment_type):
        def next_context(self):
            events.append("context")
            return super().next_context()

        def step(self, action):
            events.append("feedback")
            return super().step(action)

    class ObservedMetrics(metrics_type):
        def record(self, reward):
            events.append("metrics")
            return super().record(reward)

    class FixedPolicy:
        def select_action(self, context):
            events.append("select")
            assert context.shape == (4,)
            return SimpleNamespace(action=0)

        def update(self, context, decision, reward):
            events.append("update")
            assert context.shape == (4,) and decision.action == 0
            assert reward in (0, 1)
            observed_rewards.append(reward)

    def factory(name, *, config, seed):
        # The constructor receives settings and seed, never the environment/labels.
        assert name == "nb1" and seed == 2 and config == small_config
        return FixedPolicy()

    monkeypatch.setattr(runner, "ClassificationStream", ObservedEnvironment)
    monkeypatch.setattr(runner, "MetricsTracker", ObservedMetrics)
    monkeypatch.setattr(runner, "create_algorithm", factory)
    checkpoints = []
    result = runner.run_one(
        "nb1", config=small_config, seed=2, contexts=contexts, labels=labels,
        on_checkpoint=checkpoints.append,
    )
    assert events == ["context", "select", "feedback", "update", "metrics"] * 7
    # Original types are [1,2,1,2]; shifts happen before rounds 4 and 7.
    assert observed_rewards == [1, 0, 1, 1, 0, 1, 1]
    assert result["summary"]["cumulative_reward"] == 5
    assert result["summary"]["oracle_regret"] == 2
    assert result["drift_rounds"] == [4, 7]
    assert [point["round"] for point in checkpoints] == [2, 4, 6, 7]
    digest = hashlib.sha256()
    for index in [0, 1, 2, 3, 0, 1, 2]:
        digest.update(index.to_bytes(8, byteorder="little", signed=False))
    assert result["record_order_sha256"] == digest.hexdigest()


@pytest.mark.parametrize("mode", ["stationary", "abrupt_drift"])
def test_all_algorithms_share_streams_and_return_cross_seed_results(small_config, samples, mode):
    contexts, labels = samples
    if mode == "abrupt_drift":
        small_config["environment"].update(mode=mode, drift_interval=3, drift_step=1)
    before = deepcopy(small_config)
    results = runner.run_experiment(config=small_config, contexts=contexts, labels=labels)
    assert small_config == before
    assert len(results["runs"]) == 8
    assert set(results["mean_curves"]) == set(runner.ALGORITHM_NAMES)
    for seed in (2, 3):
        runs = [run for run in results["runs"] if run["seed"] == seed]
        assert len({run["record_order_sha256"] for run in runs}) == 1
        assert [run["algorithm"] for run in runs] == list(runner.ALGORITHM_NAMES)
        for run in runs:
            assert run["rounds"] == run["requested_rounds"] == 7
            assert run["summary"]["oracle_regret"] == 7 - run["summary"]["cumulative_reward"]
            assert run["drift_rounds"] == ([4, 7] if mode == "abrupt_drift" else [])
            assert [point["round"] for point in run["curve"]] == [2, 4, 6, 7]
            assert run["summary"]["tail_window_actual"] == 3
            assert run["nb3_selector_reward_rule"] == ("team_reward" if run["algorithm"] == "nb3" else None)
    for name, curve in results["mean_curves"].items():
        rewards = [run["summary"]["cumulative_reward"] for run in results["runs"] if run["algorithm"] == name]
        assert curve[-1]["seed_count"] == 2
        assert curve[-1]["cumulative_reward_mean"] == pytest.approx(sum(rewards) / 2)
    json.dumps(results, allow_nan=False)


@pytest.mark.parametrize("name", runner.ALGORITHM_NAMES)
def test_repeated_runs_reproduce_metrics_but_do_not_compare_timings(small_config, samples, name):
    contexts, labels = samples
    first = runner.run_one(name, config=small_config, seed=2, contexts=contexts, labels=labels)
    second = runner.run_one(name, config=small_config, seed=2, contexts=contexts, labels=labels)
    for field in ("summary", "curve", "record_order_sha256", "drift_rounds", "config"):
        assert first[field] == second[field]


def test_nonlooping_run_reports_actual_length_and_final_checkpoint(small_config, samples):
    small_config["environment"]["loop"] = False
    contexts, labels = samples
    points = []
    result = runner.run_one(
        "linucb", config=small_config, contexts=contexts, labels=labels,
        on_checkpoint=points.append,
    )
    assert result["requested_rounds"] == 7 and result["rounds"] == 4
    assert [point["round"] for point in points] == [2, 4]
    assert result["curve"][-1]["round"] == 4


def test_iterator_loads_once_and_creates_fresh_algorithms(small_config, samples, monkeypatch):
    contexts, labels = samples
    loads, identities = [], []
    original_factory = runner.create_algorithm

    def load(config):
        loads.append(config)
        return contexts, labels, {"synthetic_fixture": True}

    def factory(name, *, config, seed):
        algorithm = original_factory(name, config=config, seed=seed)
        identities.append(algorithm)  # Keep instances alive to compare identities.
        return algorithm

    monkeypatch.setattr(runner, "load_prepared", load)
    monkeypatch.setattr(runner, "create_algorithm", factory)
    runs = list(runner.iter_runs(config=small_config))
    assert len(loads) == 1 and len(runs) == 8
    assert len({id(algorithm) for algorithm in identities}) == 8
    assert all(run["data_metadata"] == {"synthetic_fixture": True} for run in runs)


@pytest.mark.parametrize("field,values", [
    ("seeds", []), ("seeds", [2, 2]), ("seeds", [-1]),
    ("algorithms", []), ("algorithms", ["nb1", "nb1"]), ("algorithms", ["unknown"]),
])
def test_runner_rejects_invalid_run_lists_before_loading(small_config, monkeypatch, field, values):
    small_config["experiment"][field] = values
    def forbidden_load(config):
        pytest.fail("Invalid experiment settings must fail before data loading")
    monkeypatch.setattr(runner, "load_prepared", forbidden_load)
    with pytest.raises(ValueError):
        list(runner.iter_runs(config=small_config))


def test_runner_rejects_unpaired_data_and_unknown_algorithms(small_config, samples):
    contexts, labels = samples
    with pytest.raises(ValueError, match="both"):
        runner.run_one("nb1", config=small_config, contexts=contexts)
    with pytest.raises(ValueError, match="both"):
        list(runner.iter_runs(config=small_config, labels=labels))
    with pytest.raises(ValueError, match="Unknown"):
        runner.run_one("unknown", config=small_config, contexts=contexts, labels=labels)


def test_runner_detects_stream_pairing_mismatch(small_config, samples, monkeypatch):
    contexts, labels = samples
    small_config["experiment"].update(seeds=[2], algorithms=["nb1", "linucb"])
    def mismatched_run(name, **kwargs):
        return {"record_order_sha256": name, "rounds": 7, "drift_rounds": []}
    monkeypatch.setattr(runner, "run_one", mismatched_run)
    runs = runner.iter_runs(config=small_config, contexts=contexts, labels=labels)
    next(runs)
    with pytest.raises(RuntimeError, match="identical streams"):
        next(runs)

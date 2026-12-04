"""Regression checks for replay, alarms, timing and exact interrupted recovery."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from configs.track5 import CONFIG, REPRODUCTION_CONFIGS, benchmark_config
from neuralbandit.environments.classification_stream import ClassificationStream
from neuralbandit.evaluation.drift_metrics import drift_metrics
from neuralbandit.nonstationary.drift_detector import Alarm, DriftLSTM, OnlineDriftDetector, feature_names
from neuralbandit.nonstationary.replay_buffer import Experience, ReplayBuffer
from neuralbandit.runner import (
    ALGORITHM_NAMES, algorithm_state, create_algorithm, iter_trace_chunks, load_checkpoint, load_model, run_one,
)


@pytest.fixture
def samples():
    return np.eye(4, dtype=np.uint8), np.array([1, 2, 3, 2])


def write_detector(path, *, threshold=.7, force_high=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        model = DriftLSTM(6, 4)
    if force_high:
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(6)
    bundle = {
        "version": 1, "normalization": "identity", "features": feature_names(3),
        "hidden_size": 4, "model_state": model.state_dict(),
        "alarm": {"threshold": threshold, "consecutive": 3, "cooldown": 8,
                  "rearm_below": threshold - .1, "rearm_rounds": 2},
    }
    torch.save(bundle, path)
    return bundle


@pytest.fixture
def config(tmp_path):
    config = deepcopy(CONFIG)
    config["experiment"].update(rounds=24, seeds=[13])
    config["data"].update(context_dim=4, n_actions=3)
    config["committee"].update(hidden_widths=[2, 3], learning_rates=[.1])
    config["environment"].update(drift_interval=12, shuffle=False, random_start=False)
    config["evaluation"]["log_interval"] = 3
    config["track5"]["replay"].update(window_size=4, frequency=2, batch_size=3)
    path = tmp_path / "detector.pt"
    write_detector(path)
    config["track5"]["detector"] = {"path": str(path)}
    return config


def assert_state(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            assert_state(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_state(first, second)
    else:
        assert left == right


def run(name, config, samples, path, **kwargs):
    return run_one(name, config=config, contexts=samples[0], labels=samples[1],
                   artifact_dir=path, checkpoint_interval=3, trace_chunk_size=5, **kwargs)


def trace(result):
    chunks = list(iter_trace_chunks(result["artifacts"]["trace_index"]))
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def core_state(result):
    state = load_checkpoint(result["artifacts"]["model"])["algorithm_state"]
    return {key: value for key, value in state.items() if key != "track5"}


def test_periodic_calibration_labels_and_matches_each_change(config, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_drift_detector as calibration

    opts = SimpleNamespace(
        drift_interval=8, response_rounds=2, seed=511, policies=["nb2"],
        train_streams=2, validation_streams=2, test_streams=2,
    )
    monkeypatch.setattr(calibration, "_generate_pending", lambda *_: None)
    monkeypatch.setattr(calibration, "_read_observations", lambda _, output: output.fill(0))
    inputs, targets, metadata = calibration.generate_trajectories(config, opts, tmp_path)
    calibration.validate_trajectories(inputs, targets, metadata)
    stationary, periodic = metadata["trajectories"][-2:]
    assert stationary["drift_rounds"] == []
    assert periodic["drift_rounds"] == [9, 17]
    assert not targets[-2].any()
    np.testing.assert_array_equal(np.flatnonzero(targets[-1]) + 1, [9, 10, 17, 18])

    scores = np.zeros((2, 24))
    scores[0, 3] = 0.9
    scores[1, [8, 17]] = 0.9
    settings = {"threshold": 0.7, "consecutive": 1, "cooldown": 0, "rearm_below": 0.3, "rearm_rounds": 1}
    summary, rows = calibration.evaluate_alarms(scores, [stationary, periodic], settings, match_window=2)
    assert rows[1]["matched_alarm_rounds"] == {9: 9, 17: 18}
    assert (summary["hits"], summary["misses"], summary["extra_alarms"]) == (2, 0, 1)
    assert summary["mean_detection_delay"] == 0.5


def test_calibration_recovers_exact_observations_after_interruption(config, samples, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_drift_detector as calibration
    from neuralbandit.nonstationary.drift_detector import observation

    del config["track5"]
    config["evaluation"]["log_interval"] = 2
    seed = config["experiment"]["seeds"][0]
    spec = {"split": "train", "seed": seed, "policy": "nb2", "drift_round": 7}
    monkeypatch.setattr(calibration, "_trajectory_data", (*samples, {}), raising=False)
    directory = tmp_path / "trajectory"
    original_run = calibration.run_one

    class Interrupted(Exception):
        pass

    def interrupted_run(*args, **kwargs):
        def interrupt(point):
            if point["round"] == 8:
                raise Interrupted()

        kwargs["on_checkpoint"] = interrupt
        return original_run(*args, **kwargs)

    monkeypatch.setattr(calibration, "run_one", interrupted_run)
    with pytest.raises(Interrupted):
        calibration._generate(spec, config, directory, checkpoint_interval=4)
    assert load_checkpoint(directory / "checkpoint.pt")["environment"]["completed_rounds"] == 8
    monkeypatch.setattr(calibration, "run_one", original_run)
    calibration._generate(spec, config, directory, checkpoint_interval=4)

    reference = deepcopy(config)
    reference["environment"].update(drift_interval=None, drift_schedule=[spec["drift_round"]])
    stream = ClassificationStream(*samples, config=reference, seed=seed)
    policy = create_algorithm("nb2", config=reference, seed=seed)
    expected = []
    while not stream.exhausted:
        context = stream.next_context()
        decision = policy.select_action(context)
        reward = stream.step(decision.action)
        expected.append(observation(policy.n_actions, decision.action, decision.scores[decision.action], reward))
        policy.update(context, decision, reward)
    actual = np.empty_like(np.stack(expected))
    calibration._read_observations(directory, actual)
    np.testing.assert_array_equal(actual, np.stack(expected))


@pytest.mark.parametrize("mode", ("stationary", "abrupt_drift"))
def test_official_cli_inherits_reproduction_protocol(mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_experiment import build_parser, prepare_config, project_path

    parser = build_parser()
    args = parser.parse_args(["--config", "track5", "--mode", mode, "--algorithms", "nb2_window_replay"])
    actual = prepare_config(args, parser)
    original = deepcopy(REPRODUCTION_CONFIGS[mode])
    original["data"]["prepared_path"] = str(project_path(original["data"]["prepared_path"]))
    actual.pop("track5")
    for config in (original, actual):
        del config["experiment"]["algorithms"], config["experiment"]["output_dir"]
    assert actual == original
    assert ("nb2_oracle_reset" in benchmark_config(mode)["experiment"]["algorithms"]) == (mode == "abrupt_drift")


def test_analysis_pairs_archived_baselines_and_rejects_protocol_mismatch(config, samples, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_track5 import collect, compare

    archive_config = deepcopy(config)
    del archive_config["track5"]
    archive_config["experiment"]["algorithms"] = list(ALGORITHM_NAMES)
    config["experiment"]["algorithms"] = ["nb2_window_replay"]
    config["track5"]["metrics"].update(pre_window=6, post_window=6, recovery_block=2)
    solutions, archive = tmp_path / "track5", tmp_path / "reproduction"
    for root, settings in ((solutions, config), (archive, archive_config)):
        runs = [run(name, settings, samples, root / "artifacts" / f"{name}_seed_13")
                for name in settings["experiment"]["algorithms"]]
        saved = {
            "schema_version": 1, "status": "complete", "config": settings,
            "data_metadata": {}, "runs": runs,
        }
        (root / "manifest.json").write_text(json.dumps(saved), encoding="utf-8")

    groups, _, _, _ = collect([solutions], [archive])
    group, = groups.values()
    assert len(group["runs"]) == 5
    baseline = group["runs"]["nb2", 13]
    assert baseline["source"] == "reproduction" and baseline["tail_window"] == 24
    assert baseline["record_order_sha256"] == group["runs"]["nb2_window_replay", 13]["record_order_sha256"]
    pairs, _ = compare(group)
    assert len(pairs) == 1 and pairs[0]["reference"] == "nb2"

    path = archive / "manifest.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["config"]["evaluation"]["tail_window"] = 12
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="Reproduction configuration"):
        collect([solutions], [archive])


@pytest.mark.parametrize("name", ("nb2_oracle_reset", "nb3_lstm_replay_reset"))
def test_extend_completed_run_matches_uninterrupted_run(name, config, samples, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import configs.track5 as track5_config
    import run_experiment

    prepared = tmp_path / "samples.npz"
    np.savez(prepared, contexts=samples[0], labels=samples[1], metadata=json.dumps({"dataset": "test"}))
    config["environment"]["drift_interval"] = 6
    config["evaluation"]["log_interval"] = 7
    monkeypatch.setattr(track5_config, "benchmark_config", lambda mode: deepcopy(config))
    common = ["--config", "track5", "--algorithms", name, "--data", str(prepared),
              "--checkpoint-interval", "7", "--trace-chunk-size", "20", "--quiet"]
    if name == "nb3_lstm_replay_reset":
        common += ["--detector", config["track5"]["detector"]["path"]]
    partial, extended, continuous = [tmp_path / directory for directory in ("partial", "extended", "continuous")]
    assert run_experiment.main([*common, "--rounds", "12", "--output-dir", str(partial)]) == 0
    assert run_experiment.main([*common, "--rounds", "18", "--output-dir", str(continuous)]) == 0

    def fingerprints(directory):
        return {str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
                for path in directory.rglob("*") if path.is_file()}

    before = fingerprints(partial)
    command = ["--extend-from", str(partial), "--rounds", "18", "--output-dir", str(extended)]
    with pytest.raises(SystemExit, match="2"):
        run_experiment.main([*command, "--rounds", "12"])
    with pytest.raises(SystemExit, match="2"):
        run_experiment.main([*command, "--output-dir", str(partial)])
    assert not extended.exists()

    # Stop after the first durable checkpoint of the additional segment.
    class Interrupted(Exception):
        pass

    def interrupt(point):
        assert point["round"] == 14
        raise Interrupted

    monkeypatch.setattr(run_experiment, "print_checkpoint", interrupt)
    with pytest.raises(Interrupted):
        run_experiment.main(command)
    assert run_experiment.main([*command, "--resume", "--quiet"]) == 0
    assert run_experiment.main([*command, "--resume", "--quiet"]) == 0

    filename = f"{name}_seed_13.json"
    after, expected = [json.loads((directory / filename).read_text(encoding="utf-8"))
                       for directory in (extended, continuous)]
    for field in ("summary", "curve", "drift_rounds", "record_order_sha256"):
        assert after[field] == expected[field]
    assert after["drift_rounds"] == [7, 13]
    expected_trace = trace(expected)
    for key, values in trace(after).items():
        np.testing.assert_array_equal(values, expected_trace[key])
    assert_state(load_checkpoint(after["artifacts"]["model"])["algorithm_state"],
                 load_checkpoint(expected["artifacts"]["model"])["algorithm_state"])
    assert after["continuation"]["continued_from_round"] == 12
    assert after["continuation"]["added_rounds"] == 6
    assert after["continuation"]["added_reward"] == int(expected_trace["reward"][12:].sum())
    assert after["continuation"]["added_loop_seconds"] > 0
    assert fingerprints(partial) == before


@pytest.mark.parametrize("name", ("nb1", "nb2", "nb3"))
def test_disabled_adaptation_preserves_original_interactions_and_models(name, config, samples, tmp_path):
    baseline = deepcopy(config)
    del baseline["track5"]
    original = run(name, baseline, samples, tmp_path / "original")
    recorded = run(name, config, samples, tmp_path / "recorded")
    original_trace, recorded_trace = trace(original), trace(recorded)
    for key in original_trace:
        np.testing.assert_array_equal(original_trace[key], recorded_trace[key])
    assert_state(core_state(original), core_state(recorded))


def test_ring_uses_copies_and_alarm_and_decay_weights():
    class ChoiceRecorder:
        def choice(self, total, *, size, replace, p):
            assert not replace
            self.p = p
            return np.arange(size)

    rng = ChoiceRecorder()
    buffer = ReplayBuffer(2, 4, rng)
    context = np.array([0, 1], dtype=np.uint8)
    buffer.append(Experience(1, context, 0, 1, .08))
    context[:] = 1
    sample, = buffer.sample(4, round_=2, mode="window")
    np.testing.assert_array_equal(sample.context, [0, 1])
    assert sample.action_probability == .08
    for round_ in range(2, 7):
        buffer.append(Experience(round_, context, 0, 1, .08))
    records = buffer.sample(4, round_=7, mode="alarm", last_alarm=5, alpha=.25)
    assert [r.round for r in records] == [3, 4, 5, 6]
    np.testing.assert_allclose(rng.p, [.1, .1, .4, .4])
    buffer.sample(4, round_=7, mode="decay", half_life=1)
    np.testing.assert_allclose(rng.p, np.array([1, 2, 4, 8]) / 15)
    buffer.sample(4, round_=7, mode="alarm", last_alarm=2, alpha=.25)
    assert rng.p is None


def test_full_history_resizes_and_restores_sample_order():
    buffer = ReplayBuffer(2, None, np.random.default_rng(71))
    for round_ in range(1, 1032):
        context = np.array([.25, 1.0]) if round_ == 500 else np.array([0, 1], dtype=np.uint8)
        buffer.append(Experience(round_, context, 0, 1, .25))
    assert buffer.size == buffer.next_index == 1031
    assert buffer.contexts.dtype == np.float32 and buffer.contexts[499, 0] == .25
    state = buffer.state_dict()
    restored = ReplayBuffer(2, None, np.random.default_rng(999))
    restored.load_state_dict(state)
    actual = restored.sample(12, round_=1032, mode="full")
    expected = buffer.sample(12, round_=1032, mode="full")
    assert [record.round for record in actual] == [record.round for record in expected]
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left.context, right.context)


@pytest.mark.parametrize("base", ("nb2", "nb3"))
def test_full_replay_matches_large_window(base, config, samples, tmp_path):
    config["track5"]["replay"]["window_size"] = config["experiment"]["rounds"]
    full = run(f"{base}_full_replay", config, samples, tmp_path / "full")
    window = run(f"{base}_window_replay", config, samples, tmp_path / "window")
    for key, rows in trace(full).items():
        np.testing.assert_array_equal(rows, trace(window)[key])
    assert_state(core_state(full), core_state(window))
    replay_rounds = trace(window)["replay_rounds"]
    assert np.count_nonzero(replay_rounds) == 1 + 11 * 3
    assert (replay_rounds < np.arange(1, 25)[:, None]).all()
    assert window["track5"]["interaction_rounds"] == 24
    assert window["track5"]["optimizer_steps"] == (24 + 34) * 2


@pytest.mark.parametrize("threshold,alpha,alarms", ((.7, 1.0, [3]), (1.0, .2, [])))
def test_alarm_replay_degenerates_to_uniform(threshold, alpha, alarms, config, samples, tmp_path):
    config["track5"]["replay"]["alpha"] = alpha
    write_detector(config["track5"]["detector"]["path"], threshold=threshold)
    uniform = run("nb2_window_replay", config, samples, tmp_path / "uniform")
    guided = run("nb2_lstm_replay", config, samples, tmp_path / "guided")
    assert guided["track5"]["alarm_rounds"] == alarms
    for key in ("action", "reward", "scores", "replay_rounds", "model_index", "model_probability"):
        np.testing.assert_array_equal(trace(uniform)[key], trace(guided)[key])
    assert_state(core_state(uniform), core_state(guided))


@pytest.mark.parametrize("name", ("nb1", "nb2", "nb3"))
def test_replay_uses_historical_propensity_and_does_not_settle_exp3(name, config, samples):
    algorithm = create_algorithm(name, config=config, seed=13)
    before = algorithm_state(algorithm, name)
    context, action, probability = samples[0][0], 1, .125
    networks = [algorithm.models[action]] if name == "nb1" else [m[action] for m in algorithm.models]
    with torch.no_grad():
        x = torch.as_tensor(context, dtype=torch.float32)
        expected = [float(.5 * (model(x) - 1).square() / probability) for model in networks]
    losses = algorithm.train_observed_reward(context, action, 1, probability)
    assert list(np.atleast_1d(losses)) == pytest.approx(expected)
    after = algorithm_state(algorithm, name)
    assert_state(before["selectors"], after["selectors"])
    assert_state(before["action_rng"], after["action_rng"])
    changed = []
    for key in before["models"]:
        parts = key.split(".")
        model_action = int(parts[0] if name == "nb1" else parts[1])
        equal = torch.equal(before["models"][key], after["models"][key])
        if model_action != action:
            assert equal
        elif not equal:
            changed.append(key)
    assert len(changed) >= len(networks)


@pytest.mark.parametrize("base,selector_count", (("nb2", 1), ("nb3", 3)))
def test_reset_preserves_reward_networks_optimizers_and_rng(base, selector_count, config, samples):
    algorithm = create_algorithm(f"{base}_oracle_reset", config=config, seed=13)
    context = samples[0][0]
    decision = algorithm.select_action(context)
    algorithm.update(context, decision, 1)
    before = algorithm_state(algorithm, f"{base}_oracle_reset")
    assert len(algorithm.selectors) == selector_count
    assert any(np.ptp(selector.log_weights) > 0 for selector in algorithm.selectors)
    algorithm.oracle_signal()
    after = algorithm_state(algorithm, f"{base}_oracle_reset")
    for selector in algorithm.selectors:
        np.testing.assert_array_equal(selector.probabilities(), np.full(2, .5))
    for key in ("models", "optimizers", "action_rng"):
        assert_state(before[key], after[key])
    for first, second in zip(before["selectors"], after["selectors"]):
        assert_state(first["rng"], second["rng"])


def test_alarm_requires_low_streak_and_cooldown():
    alarm = Alarm(threshold=.7, consecutive=2, cooldown=6, rearm_below=.5, rearm_rounds=2)
    sequence = [.9, .9, .9, .9, .4, .4, .4, .4, .9, .9, .9]
    assert [t for t, score in enumerate(sequence, 1) if alarm.observe(t, score)] == [2, 10]


def test_online_lstm_matches_causal_sequence_model(tmp_path):
    path = tmp_path / "lstm.pt"
    bundle = write_detector(path, force_high=False)
    sequence = [(0, .7, 0), (2, .4, 1), (1, .9, 0)]
    model = DriftLSTM(6, bundle["hidden_size"])
    model.load_state_dict(bundle["model_state"])
    from neuralbandit.nonstationary.drift_detector import observation
    features = np.array([observation(3, *step) for step in sequence])
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(features[None]))
    detector = OnlineDriftDetector(bundle, "test", 3, bundle["alarm"])
    actual = [detector.observe(t, *step)[0] for t, step in enumerate(sequence, 1)]
    np.testing.assert_allclose(actual, logits.sigmoid().numpy()[0], rtol=1e-6, atol=1e-7)


def test_oracle_resets_after_first_new_reward_and_no_schedule_leaks(config, samples, tmp_path):
    base = run("nb2", config, samples, tmp_path / "base")
    oracle = run("nb2_oracle_reset", config, samples, tmp_path / "oracle")
    assert oracle["track5"]["reset_events"] == [{"round": 13, "effective_round": 14, "reason": "known_drift"}]
    for key in ("action", "reward", "scores", "model_index", "model_probability"):
        np.testing.assert_array_equal(trace(base)[key][:13], trace(oracle)[key][:13])
    assert trace(oracle)["selector_entropy"][13] == pytest.approx(1.)
    assert trace(oracle)["model_probability"][13] == .5
    adaptive = create_algorithm("nb2_lstm_replay_reset", config=config, seed=13)
    stable_policy = create_algorithm("nb2_lstm_replay_reset", config=config, seed=13)
    assert "environment" not in adaptive.core.config and "track5" not in adaptive.core.config
    stationary = deepcopy(config)
    stationary["environment"].update(mode="stationary", drift_interval=None)
    drift = ClassificationStream(*samples, config=config, seed=13)
    stable = ClassificationStream(*samples, config=stationary, seed=13)
    for round_ in range(1, 14):
        x, same = drift.next_context(), stable.next_context()
        np.testing.assert_array_equal(x, same)
        decision = adaptive.select_action(x)
        stable_decision = stable_policy.select_action(same)
        assert decision == stable_decision
        shifted_reward, old_reward = drift.step(decision.action), stable.step(stable_decision.action)
        if round_ < 13:
            assert shifted_reward == old_reward
        adaptive.update(x, decision, shifted_reward)
        stable_policy.update(same, stable_decision, old_reward)


@pytest.mark.parametrize("base", ("nb2", "nb3"))
def test_exact_resume_after_alarm_and_ring_overwrite(base, config, samples, tmp_path):
    name = f"{base}_lstm_replay_reset"
    expect = run(name, config, samples, tmp_path / "continuous")

    class Interrupted(Exception):
        pass

    def interrupt(point):
        if point["round"] == 9:
            raise Interrupted

    interrupted = tmp_path / "interrupted"
    with pytest.raises(Interrupted):
        run(name, config, samples, interrupted, on_checkpoint=interrupt)
    state = load_checkpoint(interrupted / "checkpoint.pt")["algorithm_state"]["track5"]
    assert state["rounds"] == 9 and state["alarms"] == [3]
    assert state["buffer"]["size"] == 4 and state["buffer"]["next_index"] == 1
    actual = run(name, config, samples, interrupted, resume=True)
    assert expect["summary"] == actual["summary"]
    for key, values in trace(expect).items():
        np.testing.assert_array_equal(values, trace(actual)[key])
    assert_state(load_checkpoint(expect["artifacts"]["model"])["algorithm_state"],
                 load_checkpoint(actual["artifacts"]["model"])["algorithm_state"])
    assert load_model(actual["artifacts"]["model"]).rounds == 24
    write_detector(config["track5"]["detector"]["path"], threshold=.9)
    with pytest.raises(ValueError, match="detector weights"):
        run(name, config, samples, interrupted, resume=True)


def test_scheduled_label_change_is_first_new_round(config, samples):
    config["environment"].update(drift_interval=None, drift_schedule=[3, 8])
    environment = ClassificationStream(*samples, config=config, seed=13)
    assert environment.drift_rounds == (3, 8)
    for t in range(1, 13):
        environment.next_context()
        raw_label = samples[1][(t - 1) % 4]
        correct = (raw_label - 1 + int(t >= 3) + int(t >= 8)) % 3
        assert environment.step(int(correct)) == 1


def test_metrics_bookkeeping_for_complete_and_censored_phases():
    settings = {"pre_window": 5, "post_window": 5, "recovery_block": 2,
                "recovery_blocks": 3, "recovery_fraction": .95, "alarm_match_window": 4}
    rewards = np.array([1] * 6 + [0, 0] + [1] * 8 + [0, 0, 0, 0])
    replay = np.zeros((20, 2), dtype=int)
    replay[8] = [5, 7]
    rows, detection = drift_metrics(rewards, [7, 17], settings, alarms=[5, 8, 9], replay_rounds=replay)
    assert rows[0]["post_window_oracle_regret"] == 2
    assert rows[0]["recovery_status"] == "recovered" and rows[0]["recovery_rounds"] == 8
    assert rows[0]["post_pre_drift_replay_fraction"] == .5 and rows[0]["post_replay_mean_age"] == 3
    assert rows[1]["post_window_oracle_regret"] is None
    assert rows[1]["recovery_status"] == "right_censored" and rows[1]["recovery_observed_rounds"] == 4
    assert detection["alarm_hits"] == 1 and detection["alarm_misses"] == 1
    assert detection["extra_alarms"] == 2 and detection["mean_detection_delay"] == 1

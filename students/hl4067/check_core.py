"""Quick deterministic checks of the frozen NeuralBandit2 implementation.

Run from the project directory with ``python check_core.py``.
Uses small synthetic arrays only; no dataset download, experiment runner,
result-cache access, or output-file writes are performed.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from nb2_experiments import (
    ClassificationBanditEnv,
    NeuralBandit1,
    NeuralBandit2,
    SelectorCommittee,
)


def snapshot_networks(committee):
    return [(m.W_hidden.copy(), m.W_output.copy()) for m in committee.models]


def assert_same_networks(left, right):
    for (lh, lo), (rh, ro) in zip(left, right):
        np.testing.assert_array_equal(lh, rh)
        np.testing.assert_array_equal(lo, ro)


def check_gradient_and_action_isolation():
    """Compare actual updates to central differences of the prediction loss."""
    largest_error = 0.0
    cases = [
        (0, 1.0, 1.0, np.array([0.2, -0.7, 0.4])),
        (1, 0.0, 0.2, np.array([-0.6, 0.3, 0.8])),
        (2, 1.0, 0.73, np.array([0.9, 0.4, -0.5])),
    ]
    h = 1e-6
    for action, reward, propensity, context in cases:
        model = NeuralBandit1(3, 3, hidden_dim=4, learning_rate=0.07, seed=27)
        before_h, before_o = model.W_hidden.copy(), model.W_output.copy()

        def loss():
            prediction = float(model.predict(context)[action])
            return 0.5 * (prediction - reward) ** 2

        numerical = []
        for weights in (model.W_hidden, model.W_output):
            gradient = np.zeros_like(weights[action])
            for index in np.ndindex(weights[action].shape):
                full_index = (action,) + index
                original = weights[full_index]
                weights[full_index] = original + h
                plus = loss()
                weights[full_index] = original - h
                minus = loss()
                weights[full_index] = original
                gradient[index] = (plus - minus) / (2.0 * h)
            numerical.append(gradient)

        model.update(context, action, reward, propensity)
        observed = [
            (before_h[action] - model.W_hidden[action]) / (0.07 / propensity),
            (before_o[action] - model.W_output[action]) / (0.07 / propensity),
        ]
        for analytic, finite_difference in zip(observed, numerical):
            np.testing.assert_allclose(
                analytic, finite_difference, rtol=3e-5, atol=2e-8
            )
            largest_error = max(
                largest_error, float(np.max(np.abs(analytic - finite_difference)))
            )
        unchanged = [a for a in range(3) if a != action]
        np.testing.assert_array_equal(before_h[unchanged], model.W_hidden[unchanged])
        np.testing.assert_array_equal(before_o[unchanged], model.W_output[unchanged])
        assert not np.array_equal(before_h[action], model.W_hidden[action])
        assert not np.array_equal(before_o[action], model.W_output[action])
    print(f"PASS: finite-difference gradients and action isolation (max error {largest_error:.3e})")


def committee_options():
    return dict(
        input_dim=3,
        n_actions=3,
        model_specs=[(1, 0.01), (3, 0.05), (5, 0.1)],
        action_exploration=0.2,
        model_exploration=0.1,
        seed=42,
    )


def check_committee_action_isolation():
    committee = SelectorCommittee(**committee_options())
    context = np.array([0.3, -0.4, 0.7])
    action, decision = committee.choose_action(context)
    before = snapshot_networks(committee)
    committee.update(context, action, 1.0, decision)
    other_actions = [a for a in range(3) if a != action]
    for (old_h, old_o), model in zip(before, committee.models):
        np.testing.assert_array_equal(old_h[other_actions], model.W_hidden[other_actions])
        np.testing.assert_array_equal(old_o[other_actions], model.W_output[other_actions])
        assert not np.array_equal(old_h[action], model.W_hidden[action])
        assert not np.array_equal(old_o[action], model.W_output[action])
    print("PASS: every committee candidate updates only the observed action")


def check_unit_discount_equivalence():
    contexts = np.random.default_rng(91).normal(size=(128, 3))
    for rule in ("ipw", "sgd"):
        agents = [
            SelectorCommittee(**committee_options(), selector="original", neural_update=rule),
            SelectorCommittee(
                **committee_options(), selector="discounted",
                neural_update=rule, discount_factor=1.0
            ),
        ]
        if rule == "ipw":
            agents.append(NeuralBandit2(**committee_options()))
        for context in contexts:
            decisions = [agent.choose_action(context) for agent in agents]
            action0, decision0 = decisions[0]
            reward = float(action0 == int(np.argmax(context)))
            for agent, (action, decision) in zip(agents, decisions):
                assert action == action0
                assert decision["model_index"] == decision0["model_index"]
                assert decision["action_probability"] == decision0["action_probability"]
                assert decision["model_probability"] == decision0["model_probability"]
                np.testing.assert_array_equal(
                    decision["model_probabilities"], decision0["model_probabilities"]
                )
                agent.update(context, action, reward, decision)
            for agent in agents[1:]:
                np.testing.assert_array_equal(agent.log_weights, agents[0].log_weights)
                assert_same_networks(snapshot_networks(agent), snapshot_networks(agents[0]))
        print(f"PASS: discount_factor=1 equals original for {rule.upper()} (128 synthetic rounds)")


def check_drift_boundary():
    # `t` counts completed rounds. These cases explicitly check which mapping
    # applies to the next decision, including both sides of each boundary.
    cases = [
        (0, 0, 1.0),
        (499_999, 0, 1.0),   # Round 500,000: original mapping.
        (500_000, 1, 1.0),   # Round 500,001: first shifted mapping.
        (500_000, 0, 0.0),
        (999_999, 1, 1.0),
        (1_000_000, 2, 1.0),
    ]
    for completed, action, expected_reward in cases:
        env = ClassificationBanditEnv(
            np.array([[0.2, -0.4, 0.7]]), np.array([0]),
            n_actions=3, seed=8, change_interval=500_000
        )
        env.t = completed
        np.testing.assert_allclose(env.get_context(), [0.2, -0.4, 0.7])
        assert env.step(action) == expected_reward
        assert env.t == completed + 1
    print("PASS: abrupt remapping starts at round 500,001")


def check_reset_preserves_predictors_and_rng():
    options = committee_options()
    original = SelectorCommittee(**options, selector="original")
    reset = SelectorCommittee(**options, selector="reset", reset_period=3)
    initial = snapshot_networks(reset)
    contexts = np.array([[0.3, -0.4, 0.7], [-0.2, 0.8, 0.6], [0.9, 0.1, -0.5]])
    for round_index, context in enumerate(contexts, 1):
        action_o, decision_o = original.choose_action(context)
        action_r, decision_r = reset.choose_action(context)
        assert action_o == action_r
        assert decision_o["model_index"] == decision_r["model_index"]
        selector_state = copy.deepcopy(reset.selector_rng.bit_generator.state)
        action_states = [copy.deepcopy(m.action_rng.bit_generator.state) for m in reset.models]
        original.update(context, action_o, 1.0, decision_o)
        reset.update(context, action_r, 1.0, decision_r)
        assert_same_networks(snapshot_networks(original), snapshot_networks(reset))
        assert reset.selector_rng.bit_generator.state == selector_state
        for model, state in zip(reset.models, action_states):
            assert model.action_rng.bit_generator.state == state
        if round_index < 3:
            np.testing.assert_array_equal(original.log_weights, reset.log_weights)
        else:
            np.testing.assert_array_equal(reset.log_weights, np.zeros(reset.n_models))
            np.testing.assert_allclose(reset.model_probabilities(), np.full(reset.n_models, 1 / reset.n_models))
            assert np.any(original.log_weights != 0)
    assert any(
        not np.array_equal(old_h, model.W_hidden)
        for (old_h, _), model in zip(initial, reset.models)
    )
    print("PASS: periodic reset clears selector only; predictors and RNG states are retained")


def main():
    root = Path(__file__).resolve().parent
    manifest = root / "source_hashes.json"
    recorded_hashes = json.loads(manifest.read_text()) if manifest.exists() else None
    module_names = list(recorded_hashes) if recorded_hashes else ["nb2_experiments.py"]
    before = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in module_names}
    if recorded_hashes is not None:
        assert before == recorded_hashes, "Frozen module hashes do not match source_hashes.json"
    check_gradient_and_action_isolation()
    check_committee_action_isolation()
    check_unit_discount_equivalence()
    check_drift_boundary()
    check_reset_preserves_predictors_and_rng()
    after = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in module_names}
    assert after == before, "A frozen module changed during validation"
    print("All core checks passed. No experiments or result files were changed.")


if __name__ == "__main__":
    main()

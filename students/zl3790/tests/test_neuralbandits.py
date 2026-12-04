"""Hand-check model selection, importance correction, and neural update scope.

All cases use synthetic arrays in memory. No real dataset, network access,
training results, model checkpoints, or temporary data files are required.
"""

from copy import deepcopy
import math

import numpy as np
import pytest
import torch

from configs.stationary import CONFIG
from neuralbandit.algorithms.neuralbandit1 import NeuralBandit1
from neuralbandit.algorithms.neuralbandit2 import NeuralBandit2
from neuralbandit.algorithms.neuralbandit3 import NeuralBandit3
from neuralbandit.models.action_mlp import ActionMLP
from neuralbandit.selection.exp3 import EXP3, ModelSelection


@pytest.fixture
def small_config():
    config = deepcopy(CONFIG)
    config["data"].update(context_dim=2, n_actions=2)
    config["nb1"].update(hidden_width=1, learning_rate=.01)
    config["committee"].update(hidden_widths=[1], learning_rates=[.01, .1])
    config["neural"]["action_exploration"] = .2
    return config


class ForcedAction:
    """Force exploration while checking the distribution supplied by the policy."""

    def choice(self, count, p):
        assert count == 2
        np.testing.assert_allclose(p, [.9, .1])
        return 1


def set_scalar_model(model, output_weight):
    with torch.no_grad():
        model.hidden.weight.copy_(torch.tensor([[.2, -.1]]))
        model.output.weight.fill_(output_weight)


def snapshot(model):
    return [parameter.detach().clone() for parameter in model.parameters()]


def assert_unchanged(model, before):
    for parameter, old in zip(model.parameters(), before):
        assert torch.equal(parameter, old)


def assert_hand_calculated_step(model, output_weight, rate, reward, probability):
    """Analytic derivatives for x=[1,0], h=sigmoid(.2), p=sigmoid(v*h)."""
    h = 1 / (1 + math.exp(-.2))
    prediction = 1 / (1 + math.exp(-output_weight * h))
    output_delta = (prediction - reward) * prediction * (1 - prediction) / probability
    expected_output = output_weight - rate * output_delta * h
    expected_hidden = .2 - rate * output_delta * output_weight * h * (1 - h)
    assert model.output.weight.item() == pytest.approx(expected_output, rel=1e-6)
    assert model.hidden.weight[0, 0].item() == pytest.approx(expected_hidden, rel=1e-6)
    assert model.hidden.weight[0, 1].item() == pytest.approx(-.1)
    return .5 * (prediction - reward) ** 2 / probability


@pytest.mark.parametrize("width", [1, 5, 25, 50, 100])
def test_action_mlp_architecture_and_initialization(width):
    model = ActionMLP(input_dim=94, hidden_width=width, bias=False)
    assert sum(p.numel() for p in model.parameters()) == 94 * width + width
    assert model.hidden.bias is None and model.output.bias is None
    for parameter in model.parameters():
        assert ((parameter >= -.5) & (parameter <= .5)).all().item()
    scores = model(torch.zeros(3, 94))
    assert scores.shape == (3, 1)
    assert ((scores > 0) & (scores < 1)).all().item()
    assert model(torch.zeros(94)).shape == (1,)


def test_action_mlp_forward_matches_two_sigmoids():
    model = ActionMLP(2, 1)
    set_scalar_model(model, .3)
    h = 1 / (1 + math.exp(-.2))
    expected = 1 / (1 + math.exp(-.3 * h))
    assert model(torch.tensor([1., 0.])).item() == pytest.approx(expected)


@pytest.mark.parametrize("reward", [0, 1])
def test_nb1_exploration_updates_actual_action_with_inverse_probability(
    small_config, monkeypatch, reward
):
    agent = NeuralBandit1(config=small_config, seed=1)
    set_scalar_model(agent.models[0], .6)
    set_scalar_model(agent.models[1], .3)
    untouched = snapshot(agent.models[0])
    played_before = snapshot(agent.models[1])
    monkeypatch.setattr(agent, "_rng", ForcedAction())
    context = np.array([1., 0.])
    decision = agent.select_action(context)
    assert decision.greedy_action == 0 and decision.action == 1
    assert decision.action_probability == pytest.approx(.1)
    assert decision.action_probabilities == pytest.approx((.9, .1))
    assert decision.scores[1] != pytest.approx(decision.action_probability)
    assert_unchanged(agent.models[0], untouched)
    assert_unchanged(agent.models[1], played_before)
    loss = agent.update(context, decision, reward)
    expected_loss = assert_hand_calculated_step(agent.models[1], .3, .01, reward, .1)
    assert loss == pytest.approx(expected_loss, rel=1e-6)
    assert_unchanged(agent.models[0], untouched)


def test_nb1_ties_choose_first_and_zero_exploration_is_greedy(small_config):
    small_config["neural"]["action_exploration"] = 0
    agent = NeuralBandit1(config=small_config)
    with torch.no_grad():
        for parameter in agent.models.parameters():
            parameter.zero_()
    context = np.array([1., 0.])
    decision = agent.select_action(context)
    assert decision.scores == (.5, .5)
    assert decision.action == decision.greedy_action == 0
    assert decision.action_probabilities == (1., 0.)
    agent.update(context, decision, 1)


def test_exp3_hand_calculated_update_changes_only_sampled_model():
    selector = EXP3(2, gamma_model=.1, seed=2)
    np.testing.assert_array_equal(selector.log_weights, [0., 0.])
    np.testing.assert_array_equal(selector.probabilities(), [.5, .5])
    selection = selector.sample()
    np.testing.assert_array_equal(selector.log_weights, [0., 0.])
    assert selection.probability == .5
    selector.update(selection, 1)
    expected = np.zeros(2)
    expected[selection.model_index] = .1  # .1 * 1 / (2 * .5)
    np.testing.assert_allclose(selector.log_weights, expected)
    expected_probability = .9 * math.exp(.1) / (math.exp(.1) + 1) + .05
    assert selector.probabilities()[selection.model_index] == pytest.approx(expected_probability)


def test_exp3_uses_saved_probability_and_zero_reward_preserves_weights():
    selector = EXP3(2, gamma_model=.1, seed=2)
    saved = selector.sample()
    selector.update(ModelSelection(1 - saved.model_index, .5), 1)
    assert selector.probabilities()[saved.model_index] != pytest.approx(.5)
    before = selector.log_weights
    selector.update(saved, 1)
    assert selector.log_weights[saved.model_index] - before[saved.model_index] == pytest.approx(.1)
    before = selector.log_weights
    selector.update(selector.sample(), 0)
    np.testing.assert_array_equal(selector.log_weights, before)


def test_exp3_log_weights_stay_stable_and_protect_internal_state():
    selector = EXP3(2, gamma_model=.1)
    # This weight ratio cannot be exponentiated directly without overflow.
    selector._log_weights[:] = [1000., 0.]
    np.testing.assert_allclose(selector.probabilities(), [.95, .05])
    assert np.isfinite(selector.probabilities()).all()
    exposed = selector.log_weights
    exposed[:] = 0
    assert selector.log_weights[0] == 1000


@pytest.mark.parametrize("gamma", [0., 1.])
def test_exp3_boundary_exploration(gamma):
    selector = EXP3(2, gamma_model=gamma)
    selector._log_weights[:] = [math.log(3), 0]
    np.testing.assert_allclose(selector.probabilities(), [.75, .25] if gamma == 0 else [.5, .5])
    assert EXP3(1, gamma_model=gamma).sample() == ModelSelection(0, 1.)


@pytest.mark.parametrize("selection,reward", [
    (ModelSelection(-1, .5), 1), (ModelSelection(2, .5), 1),
    (ModelSelection(0, 0), 1), (ModelSelection(0, np.nan), 1),
    (ModelSelection(0, .5), -1), (ModelSelection(0, .5), np.nan),
])
def test_exp3_rejects_invalid_feedback_without_updating(selection, reward):
    selector = EXP3(2)
    before = selector.log_weights
    with pytest.raises(ValueError):
        selector.update(selection, reward)
    np.testing.assert_array_equal(selector.log_weights, before)


@pytest.mark.parametrize("reward", [0, 1])
def test_nb2_shared_updates_use_executed_policy_not_other_models(
    small_config, monkeypatch, reward
):
    agent = NeuralBandit2(config=small_config, seed=3)
    assert agent.candidate_configs == ((1, .01), (1, .1))
    # Selected configuration prefers 0; the other configuration prefers 1.
    for group, weights in zip(agent.models, ((.6, .3), (.1, .8))):
        for model, weight in zip(group, weights):
            set_scalar_model(model, weight)
    untouched = [snapshot(group[0]) for group in agent.models]
    monkeypatch.setattr(agent.selector, "sample", lambda: ModelSelection(0, .5))
    monkeypatch.setattr(agent, "_rng", ForcedAction())
    context = np.array([1., 0.])
    decision = agent.select_action(context)
    assert decision.action == 1 and decision.greedy_action == 0
    # All three values deliberately differ to catch denominator substitutions.
    assert decision.action_probability == .1
    assert decision.model_selection.probability == .5
    assert decision.scores[1] != pytest.approx(.1)
    assert decision.scores[1] != pytest.approx(.5)
    losses = agent.update(context, decision, reward)
    for index, (rate, weight) in enumerate(((.01, .3), (.1, .8))):
        expected = assert_hand_calculated_step(agent.models[index][1], weight, rate, reward, .1)
        assert losses[index] == pytest.approx(expected, rel=1e-6)
        assert_unchanged(agent.models[index][0], untouched[index])
    np.testing.assert_allclose(agent.selector.log_weights, [.1 * reward, 0.])


@pytest.mark.parametrize("rule", ["team_reward", "played_action_only"])
def test_nb3_draw_order_composite_scores_and_both_reward_rules(
    small_config, monkeypatch, rule
):
    small_config["nb3"]["selector_reward_rule"] = rule
    agent = NeuralBandit3(config=small_config, seed=4)
    for group, weights in zip(agent.models, ((.6, .8), (.1, .3))):
        for model, weight in zip(group, weights):
            set_scalar_model(model, weight)
    # q_0(0)=.5, q_1(1)=.2; these must remain distinct from final P(a)=.1.
    agent.selectors[1]._log_weights[:] = [math.log(5), 0]
    np.testing.assert_allclose(agent.selectors[1].probabilities(), [.8, .2])
    before = [selector.log_weights for selector in agent.selectors]
    untouched = [snapshot(group[0]) for group in agent.models]
    events = []

    def draw0():
        events.append("draw0")
        return ModelSelection(0, .5)

    def draw1():
        events.append("draw1")
        return ModelSelection(1, float(agent.selectors[1].probabilities()[1]))

    class OrderedAction(ForcedAction):
        def choice(self, count, p):
            assert events == ["draw0", "draw1", "score0", "score1"]
            events.append("action")
            return super().choice(count, p)

    monkeypatch.setattr(agent.selectors[0], "sample", draw0)
    monkeypatch.setattr(agent.selectors[1], "sample", draw1)
    monkeypatch.setattr(agent, "_rng", OrderedAction())
    hooks = [
        agent.models[0][0].register_forward_hook(lambda *args: events.append("score0")),
        agent.models[1][1].register_forward_hook(lambda *args: events.append("score1")),
    ]
    try:
        context = np.array([1., 0.])
        decision = agent.select_action(context)
    finally:
        for hook in hooks:
            hook.remove()
    h = 1 / (1 + math.exp(-.2))
    assert decision.scores == pytest.approx((1/(1+math.exp(-.6*h)), 1/(1+math.exp(-.3*h))))
    assert tuple(s.model_index for s in decision.model_selections) == (0, 1)
    assert decision.action == 1 and decision.greedy_action == 0
    assert decision.selector_reward_rule == rule
    losses = agent.update(context, decision, 1)
    for index, (rate, weight) in enumerate(((.01, .8), (.1, .3))):
        expected = assert_hand_calculated_step(agent.models[index][1], weight, rate, 1, .1)
        assert losses[index] == pytest.approx(expected, rel=1e-6)
        assert_unchanged(agent.models[index][0], untouched[index])
    expected0 = before[0].copy()
    if rule == "team_reward":
        expected0[0] += .1
    expected1 = before[1].copy()
    expected1[1] += .25  # .1 / (2 * .2), not .1 / (2 * P(a)).
    np.testing.assert_allclose(agent.selectors[0].log_weights, expected0)
    np.testing.assert_allclose(agent.selectors[1].log_weights, expected1)


@pytest.mark.parametrize("rule", ["team_reward", "played_action_only"])
def test_nb3_default_seven_selectors_update_only_their_sampled_entries(rule):
    config = deepcopy(CONFIG)
    config["nb3"]["selector_reward_rule"] = rule
    agent = NeuralBandit3(config=config, seed=7)
    assert len(agent.selectors) == 7
    assert len({id(s) for s in agent.selectors}) == 7
    assert len({id(s._rng) for s in agent.selectors}) == 7
    networks = [model for group in agent.models for model in group]
    assert len(networks) == 105
    assert len({next(model.parameters()).data_ptr() for model in networks}) == 105
    context = np.zeros(94, dtype=np.uint8)
    context[0] = 1
    before = [s.log_weights for s in agent.selectors]
    decision = agent.select_action(context)
    agent.update(context, decision, 1)
    for action, (selector, selection) in enumerate(zip(agent.selectors, decision.model_selections)):
        expected = before[action].copy()
        if rule == "team_reward" or action == decision.action:
            expected[selection.model_index] += .1 / (15 * selection.probability)
        np.testing.assert_allclose(selector.log_weights, expected)


@pytest.mark.parametrize("algorithm", [NeuralBandit1, NeuralBandit2, NeuralBandit3])
def test_algorithm_initialization_and_online_updates_are_reproducible(small_config, algorithm):
    state = torch.random.get_rng_state().clone()
    first = algorithm(config=small_config, seed=12)
    assert torch.equal(state, torch.random.get_rng_state())
    second = algorithm(config=small_config, seed=12)
    for left, right in zip(first.models.parameters(), second.models.parameters()):
        assert left.data_ptr() != right.data_ptr()
        assert torch.equal(left, right)
    context = np.array([1., 0.])
    unrelated_rng = np.random.default_rng(999)
    for reward in (1, 0, 1):
        unrelated_rng.random(100)
        a, b = first.select_action(context), second.select_action(context)
        assert a == b
        first.update(context, a, reward)
        second.update(context, b, reward)
        for left, right in zip(first.models.parameters(), second.models.parameters()):
            assert torch.equal(left, right)


@pytest.mark.parametrize("algorithm", [NeuralBandit1, NeuralBandit2, NeuralBandit3])
def test_algorithm_protocol_and_invalid_feedback_leave_models_unchanged(small_config, algorithm):
    agent = algorithm(config=small_config)
    context = np.array([1., 0.])
    decision = agent.select_action(context)
    before = snapshot(agent.models)
    with pytest.raises(RuntimeError):
        agent.select_action(context)
    with pytest.raises(ValueError):
        agent.update(np.array([0., 1.]), decision, 1)
    for reward in (3, -.1, np.nan):
        with pytest.raises(ValueError):
            agent.update(context, decision, reward)
    assert_unchanged(agent.models, before)
    agent.update(context, decision, 0)
    with pytest.raises(RuntimeError):
        agent.update(context, decision, 0)


@pytest.mark.parametrize("algorithm", [NeuralBandit2, NeuralBandit3])
def test_candidate_pool_and_optimizer_learning_rates_come_from_config(small_config, algorithm):
    small_config["committee"].update(hidden_widths=[1, 3], learning_rates=[.01, .1])
    agent = algorithm(config=small_config)
    assert agent.candidate_configs == ((1, .01), (1, .1), (3, .01), (3, .1))
    for index, (width, rate) in enumerate(agent.candidate_configs):
        assert all(model.hidden_width == width for model in agent.models[index])
        assert all(optimizer.param_groups[0]["lr"] == rate for optimizer in agent.optimizers[index])

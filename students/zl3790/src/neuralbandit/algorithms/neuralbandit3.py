"""NeuralBandit3 with independent per-action EXP3 configuration selectors."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import math
from numbers import Integral, Real

import numpy as np
import torch
from torch import nn

from configs.stationary import CONFIG
from neuralbandit.algorithms.neuralbandit1 import NB1Decision
from neuralbandit.models.action_mlp import ActionMLP
from neuralbandit.models.reward_training import train_reward_networks, validate_replay, validate_reward
from neuralbandit.selection.exp3 import EXP3, ModelSelection


@dataclass(frozen=True)
class NB3Decision(NB1Decision):
    """Store one configuration draw per action, then one final action draw.

    model_selections[k] records action k's model index and sampled q_k(m_k).
    action_probability is the final P(a) conditional on all configuration draws.
    selector_reward_rule records the reproduction interpretation used this round.
    """

    model_selections: tuple[ModelSelection, ...]
    selector_reward_rule: str


class NeuralBandit3:
    """Combine scores from action-specific configurations and learn online.

    Algorithm 3 does not fully specify how one reward is assigned to K selectors.
    Our default, team_reward, updates every selector's sampled configuration with
    the same observed team reward. played_action_only updates just the executed
    action's selector. Neither interpretation invents unobserved action rewards.
    Both train the played action's network in EVERY candidate configuration.
    """

    def __init__(self, *, config: dict | None = None, seed: int | None = None) -> None:
        self.config = deepcopy(CONFIG if config is None else config)
        data, neural, committee = (
            self.config["data"], self.config["neural"], self.config["committee"]
        )
        self.input_dim = data["context_dim"]
        self.n_actions = data["n_actions"]
        self.gamma = neural["action_exploration"]
        self.selector_reward_rule = self.config["nb3"]["selector_reward_rule"]
        if self.selector_reward_rule not in ("team_reward", "played_action_only"):
            raise ValueError("selector_reward_rule must be team_reward or played_action_only")
        if not isinstance(self.n_actions, Integral) or isinstance(self.n_actions, bool) or self.n_actions < 1:
            raise ValueError("n_actions must be a positive integer")
        if not isinstance(self.gamma, Real) or not math.isfinite(self.gamma) or not 0 <= self.gamma <= .5:
            raise ValueError("action_exploration must be finite and in [0, 0.5]")
        supported = {
            "optimizer": "sgd",
            "loss": "half_squared_error",
            "tie_break": "first",
            "importance_denominator": "executed_policy_action_probability",
        }
        for key, value in supported.items():
            if neural[key] != value:
                raise ValueError(f"Unsupported {key}: expected {value}")
        # Match NB2's width-major candidate order for consistent reporting.
        self.candidate_configs = tuple(product(committee["hidden_widths"], committee["learning_rates"]))
        if not self.candidate_configs:
            raise ValueError("The candidate configuration pool must not be empty")
        for width, rate in self.candidate_configs:
            if not isinstance(width, Integral) or isinstance(width, bool) or width <= 0:
                raise ValueError("Every hidden width must be a positive integer")
            if not isinstance(rate, Real) or not math.isfinite(rate) or not 0 < rate <= 1:
                raise ValueError("Every learning rate must be finite and in (0, 1]")
        self.n_models = len(self.candidate_configs)
        if seed is None:
            seed = self.config["experiment"]["seeds"][0]
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = int(seed)
        stream_id = self.config["randomness"]["algorithm_stream_ids"]["nb3"]
        init_sequence, model_sequence, action_sequence = np.random.SeedSequence(
            [self.seed, stream_id]
        ).spawn(3)
        self._rng = np.random.default_rng(action_sequence)
        self.selectors = [
            EXP3(
                self.n_models,
                gamma_model=committee["model_exploration"],
                initial_weight=committee["initial_weight"],
                rng=np.random.default_rng(sequence),
            )
            for sequence in model_sequence.spawn(self.n_actions)
        ]
        initialization = neural["initialization"]
        init_seed = int(init_sequence.generate_state(1, dtype=np.uint64)[0])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            self.models = nn.ModuleList([
                nn.ModuleList([
                    ActionMLP(
                        input_dim=self.input_dim,
                        hidden_width=width,
                        bias=neural["bias"],
                        activation=neural["activation"],
                        initialization=initialization["distribution"],
                        init_low=initialization["low"],
                        init_high=initialization["high"],
                    ).to(device="cpu", dtype=torch.float32)
                    for _ in range(self.n_actions)
                ])
                for width, _ in self.candidate_configs
            ])
        self.optimizers = [
            [torch.optim.SGD(model.parameters(), lr=rate, momentum=0, weight_decay=0)
             for model in action_models]
            for action_models, (_, rate) in zip(self.models, self.candidate_configs)
        ]
        self._pending_decision: NB3Decision | None = None
        self._pending_context: torch.Tensor | None = None

    def _context_tensor(self, context: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert exactly one context without accepting full labels or batches."""
        x = torch.as_tensor(context, dtype=torch.float32, device="cpu").detach()
        if x.shape != (self.input_dim,) or not torch.isfinite(x).all().item():
            raise ValueError(f"Context must be a finite vector of shape ({self.input_dim},)")
        return x

    def select_action(self, context: np.ndarray | torch.Tensor) -> NB3Decision:
        """Draw configurations for ALL actions before sampling ONE final action."""
        if self._pending_decision is not None:
            raise RuntimeError("Update the previous decision before selecting another action")
        x = self._context_tensor(context)
        selections = tuple(selector.sample() for selector in self.selectors)
        with torch.no_grad():
            scores = torch.cat([
                self.models[selection.model_index][action](x)
                for action, selection in enumerate(selections)
            ]).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Network scores are not finite")
        greedy = int(np.argmax(scores))
        probabilities = np.full(self.n_actions, self.gamma / self.n_actions, dtype=np.float64)
        probabilities[greedy] += 1 - self.gamma
        action = int(self._rng.choice(self.n_actions, p=probabilities))
        decision = NB3Decision(
            action=action,
            greedy_action=greedy,
            action_probability=float(probabilities[action]),
            action_probabilities=tuple(float(p) for p in probabilities),
            scores=tuple(float(s) for s in scores),
            model_selections=selections,
            selector_reward_rule=self.selector_reward_rule,
        )
        self._pending_context = x.clone()
        self._pending_decision = decision
        return decision

    def update(
        self,
        context: np.ndarray | torch.Tensor,
        decision: NB3Decision,
        reward: float,
    ) -> tuple[float, ...]:
        """Train all played-action networks with saved P(a), then update selectors.

        Neural gradient correction uses the final conditional action probability
        shared by all configurations. Each EXP3 update separately uses that
        selector's saved q_k(m_k). Return weighted losses in candidate order.
        """
        if self._pending_decision is None or decision is not self._pending_decision:
            raise RuntimeError("Update requires the current decision returned by select_action")
        x = self._context_tensor(context)
        if not torch.equal(x, self._pending_context):
            raise ValueError("Update context does not match the decision's context")
        validate_reward(reward)
        losses = self._train_reward(x, decision.action, reward, decision.action_probability)

        if decision.selector_reward_rule == "team_reward":
            actions_to_update = range(self.n_actions)
        else:
            actions_to_update = (decision.action,)
        for action in actions_to_update:
            self.selectors[action].update(decision.model_selections[action], reward)
        self._pending_decision = None
        self._pending_context = None
        return losses

    def _train_reward(self, context, action, reward, action_probability):
        networks = ((models[action], optimizers[action])
                    for models, optimizers in zip(self.models, self.optimizers))
        return train_reward_networks(context, reward, action_probability, networks)

    def train_observed_reward(self, context, action, reward, action_probability):
        """Update the observed action in each candidate using its saved propensity."""
        validate_replay(self, action, reward, action_probability)
        return self._train_reward(self._context_tensor(context), action, reward, action_probability)

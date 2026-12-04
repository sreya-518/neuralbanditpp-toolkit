"""NeuralBandit1 with one fixed configuration and independent action networks.

The paper specifies a candidate grid, not a unique standalone NB1 setting.
Our fixed width and learning rate come from CONFIG['nb1'].
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
import torch
from torch import nn

from configs.stationary import CONFIG
from neuralbandit.models.action_mlp import ActionMLP
from neuralbandit.models.reward_training import train_reward_networks, validate_replay, validate_reward


@dataclass(frozen=True)
class NB1Decision:
    """Store distinct scores, greedy action, sampled action, and sampling odds.

    action_probability is P(actual action), never the network score. Keeping the
    sampling-time probability prevents accidental recomputation during learning.
    """

    action: int
    greedy_action: int
    action_probability: float
    action_probabilities: tuple[float, ...]
    scores: tuple[float, ...]


class NeuralBandit1:
    """Select one action, observe its binary reward, and immediately update it.

    Each network uses the same fixed hidden width and SGD learning rate.
    Initialization and action sampling use RNGs separate from the data stream.
    This first implementation runs on CPU with float32 network parameters.
    """

    def __init__(self, *, config: dict | None = None, seed: int | None = None) -> None:
        self.config = deepcopy(CONFIG if config is None else config)
        data, neural, fixed = (
            self.config["data"], self.config["neural"], self.config["nb1"]
        )
        self.input_dim = data["context_dim"]
        self.n_actions = data["n_actions"]
        self.hidden_width = fixed["hidden_width"]
        self.learning_rate = fixed["learning_rate"]
        self.gamma = neural["action_exploration"]
        if not isinstance(self.n_actions, Integral) or isinstance(self.n_actions, bool) or self.n_actions < 1:
            raise ValueError("n_actions must be a positive integer")
        if not isinstance(self.learning_rate, Real) or not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be finite and in (0, 1]")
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
        if seed is None:
            seed = self.config["experiment"]["seeds"][0]
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = int(seed)
        stream_id = self.config["randomness"]["algorithm_stream_ids"]["nb1"]
        init_sequence, action_sequence = np.random.SeedSequence([self.seed, stream_id]).spawn(2)
        self._rng = np.random.default_rng(action_sequence)
        init_seed = int(init_sequence.generate_state(1, dtype=np.uint64)[0])
        initialization = neural["initialization"]
        # Restore the caller's CPU RNG after initializing all independent models.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            self.models = nn.ModuleList([
                ActionMLP(
                    input_dim=self.input_dim,
                    hidden_width=self.hidden_width,
                    bias=neural["bias"],
                    activation=neural["activation"],
                    initialization=initialization["distribution"],
                    init_low=initialization["low"],
                    init_high=initialization["high"],
                ).to(device="cpu", dtype=torch.float32)
                for _ in range(self.n_actions)
            ])
        self.optimizers = [
            torch.optim.SGD(model.parameters(), lr=self.learning_rate,
                            momentum=0, weight_decay=0)
            for model in self.models
        ]
        self._pending_decision: NB1Decision | None = None
        self._pending_context: torch.Tensor | None = None

    def _context_tensor(self, context: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert one context; labels and batches are not accepted here."""
        x = torch.as_tensor(context, dtype=torch.float32, device="cpu").detach()
        if x.shape != (self.input_dim,) or not torch.isfinite(x).all().item():
            raise ValueError(f"Context must be a finite vector of shape ({self.input_dim},)")
        return x

    def select_action(self, context: np.ndarray | torch.Tensor) -> NB1Decision:
        """Score all actions and sample from persistent epsilon-greedy exploration.

        P(k) = (1-gamma)*I[k == greedy_action] + gamma/K.
        Ties use the smallest index. Inference does not update any network.
        """
        if self._pending_decision is not None:
            raise RuntimeError("Update the previous decision before selecting another action")
        x = self._context_tensor(context)
        with torch.no_grad():
            scores = torch.cat([model(x) for model in self.models]).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Network scores are not finite")
        greedy = int(np.argmax(scores))
        probabilities = np.full(self.n_actions, self.gamma / self.n_actions, dtype=np.float64)
        probabilities[greedy] += 1 - self.gamma
        action = int(self._rng.choice(self.n_actions, p=probabilities))
        decision = NB1Decision(
            action=action,
            greedy_action=greedy,
            action_probability=float(probabilities[action]),
            action_probabilities=tuple(float(p) for p in probabilities),
            scores=tuple(float(s) for s in scores),
        )
        self._pending_context = x.clone()
        self._pending_decision = decision
        return decision

    def update(
        self,
        context: np.ndarray | torch.Tensor,
        decision: NB1Decision,
        reward: float,
    ) -> float:
        """Run one SGD step on the actually played action and return weighted loss.

        Our quadratic-loss convention is 0.5*(prediction-reward)^2. Equation (1)
        scales its gradient by 1/P(actual action). No scores, greedy-action
        probabilities, or model-selection probabilities replace this denominator.
        The paper's inconsistent action notation is interpreted as updating the
        action that was actually executed and received feedback.
        """
        if self._pending_decision is None or decision is not self._pending_decision:
            raise RuntimeError("Update requires the current decision returned by select_action")
        x = self._context_tensor(context)
        if not torch.equal(x, self._pending_context):
            raise ValueError("Update context does not match the decision's context")
        validate_reward(reward)
        loss = self._train_reward(x, decision.action, reward, decision.action_probability)
        self._pending_decision = None
        self._pending_context = None
        return loss

    def _train_reward(self, context, action, reward, action_probability):
        networks = [(self.models[action], self.optimizers[action])]
        return train_reward_networks(context, reward, action_probability, networks)[0]

    def train_observed_reward(self, context, action, reward, action_probability):
        """Train with the action probability stored when this reward was observed."""
        validate_replay(self, action, reward, action_probability)
        return self._train_reward(self._context_tensor(context), action, reward, action_probability)

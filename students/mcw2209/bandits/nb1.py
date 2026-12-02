"""NeuralBandit1 (Allesiardo et al. 2014, Algorithm 1).

One MLP per arm. Play the argmax arm with probability 1 - gamma + gamma/K, any
other arm with gamma/K. Only the played arm's network is updated, with its
gradient step scaled by 1/P(played arm) (importance weighting, Theorem 1).
"""

from __future__ import annotations

import numpy as np

from .base import Bandit, epsilon_greedy_probs, iw_scale_fn
from .exp3 import sample_one
from .nbpp import make_bank


class NeuralBandit1(Bandit):
    def __init__(
        self,
        n_features: int,
        n_arms: int,
        rng: np.random.Generator,
        hidden: int = 25,
        lr: float = 0.1,
        gamma: float = 0.005,
        init_scale: float = 0.5,
        bias: bool = False,
        importance_weighting: bool | str = True,
        iw_clip: float = 10.0,
        net: dict | None = None,
    ):
        self.n_arms = n_arms
        self.gamma = gamma
        self.iw_scale = iw_scale_fn(importance_weighting, iw_clip)
        self.rng = rng
        self.bank = make_bank(n_features, n_arms, [hidden], [lr], rng, init_scale, bias, net)

    def probs(self, x: np.ndarray) -> np.ndarray:
        scores = self.bank.forward(x)[0]
        p, _ = epsilon_greedy_probs(scores, self.gamma)
        return p

    def select(self, x):
        p = self.probs(x)
        arm = sample_one(p, self.rng)
        return arm, float(p[arm])

    def update(self, x, arm, reward, prob):
        self.bank.update(x, arm, reward, self.iw_scale(prob))

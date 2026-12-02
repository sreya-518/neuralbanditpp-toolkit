"""Shared machinery for NeuralBandit2/3: a committee of M NB1 models in one MLPBank.

Models are the grid  hidden x lr  (paper: C in {1,5,25,50,100} x lambda in
{0.01,0.1,1}, M = 15). Every model's network for the played arm is updated each
step. The importance weight uses either each model's own epsilon-greedy
probability of the played arm (`iw_prob: model`, default) or the probability with
which the committee actually played it (`iw_prob: mixture`).
"""

from __future__ import annotations

import itertools

import numpy as np

from .base import Bandit, iw_scale_fn
from .exp3 import Exp3
from .nbpp import make_bank


def model_grid(hidden, lr) -> tuple[list[int], list[float]]:
    hidden = [hidden] if np.isscalar(hidden) else list(hidden)
    lr = [lr] if np.isscalar(lr) else list(lr)
    pairs = list(itertools.product(hidden, lr))
    return [int(c) for c, _ in pairs], [float(l) for _, l in pairs]


class Committee(Bandit):
    def exp3_instances(self, n_arms: int) -> int:
        """Number of independent EXP3 instances (NB2: 1, NB3: one per arm)."""
        return 1

    def __init__(
        self,
        n_features: int,
        n_arms: int,
        rng: np.random.Generator,
        hidden=(1, 5, 25, 50, 100),
        lr=(0.01, 0.1, 1.0),
        gamma: float = 0.005,
        gamma_model: float = 0.1,
        init_scale: float = 0.5,
        bias: bool = False,
        importance_weighting: bool | str = True,
        iw_clip: float = 10.0,
        iw_prob: str = "model",
        net: dict | None = None,
    ):
        if iw_prob not in ("model", "mixture"):
            raise ValueError("iw_prob must be 'model' or 'mixture'")
        self.n_arms = self.K = n_arms
        self.rng = rng
        self.gamma = gamma
        self.hidden_sizes, self.lrs = model_grid(hidden, lr)
        self.M = len(self.hidden_sizes)
        self.bank = make_bank(n_features, n_arms, self.hidden_sizes, self.lrs, rng, init_scale, bias, net)
        self.exp3 = Exp3(self.M, gamma_model, self.exp3_instances(n_arms))
        self.iw_scale = iw_scale_fn(importance_weighting, iw_clip)
        self.iw_prob = iw_prob
        self._last = None

    def model_probs(self, scores: np.ndarray) -> np.ndarray:
        """Each model's epsilon-greedy distribution over arms, shape (M, K)."""
        p = np.full(scores.shape, self.gamma / self.K)
        p[np.arange(len(scores)), scores.argmax(axis=1)] += 1.0 - self.gamma
        return p

    def _bank_update(self, x, arm, reward, p_models, p_played):
        p = p_models[:, arm] if self.iw_prob == "model" else np.full(self.M, p_played)
        self.bank.update(x, arm, reward, self.iw_scale(p))

    def diagnostics(self) -> dict:
        return {"exp3_w": self.exp3.weights().ravel()}
